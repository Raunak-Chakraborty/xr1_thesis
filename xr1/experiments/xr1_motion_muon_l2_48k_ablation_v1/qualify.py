"""Independent, memory-bounded CLAIX CPU qualification of the historical path."""
import argparse
import gc
import hashlib
import os
from pathlib import Path
import resource
import tempfile
import traceback
from types import SimpleNamespace

import torch

from checkpoint import (BINDING_KEY, all_finite, capture_rng, check_checkpoint, check_optimizer,
                        restore_saved_rng)
from contract import (BATCH, HERE, config, digest, framework_versions, identity, native_inputs,
                      processor_identity, profile, require, sha, stage_schedule, write)
from cpu_fixtures import exact_tree, lightning_resume, lr_regression, objective
from inventory import check_model


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def phase(name):
    print(f'CPU_GATE {name} peak_self_rss_kib={rss()}', flush=True)



def tensor_hash(tensor):
    data = tensor.detach().reshape(-1).contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(data)).hexdigest()


def snapshot(named, *, selected):
    return {name: tensor_hash(param) for name, param in named if param.requires_grad is selected}


def optimizer_hash(opt):
    state = opt.state_dict()
    return dict(param_groups=state['param_groups'],
                state={idx: {key: tensor_hash(value) for key, value in slots.items()}
                       for idx, slots in state['state'].items()})


def full_weight_probe(prep, runner, sample, inputs):
    runner.configure_model()
    inventory = check_model(runner)
    require(runner.model.num_steps == 5 and runner.model.training_repeat == 4
            and runner.model.action_shape == (30, 60), 'XR-1 runtime shape/repeat drift')
    frozen = snapshot(runner.named_parameters(), selected=False)
    initial = snapshot(runner.named_parameters(), selected=True)
    params = [p for p in runner.parameters() if p.requires_grad]
    trainer = SimpleNamespace(global_step=0)
    runner.trainer = trainer

    def optimizer():
        conf = runner.configure_optimizers()
        return conf['optimizer'], conf['lr_scheduler']['scheduler']

    opt, sched = optimizer()
    check_optimizer(opt.state_dict(), 0, inventory=inventory)
    grads = {}

    def update(opt, sched, batch, *, verify_aux=False):
        runner.zero_grad(set_to_none=True)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            output = runner.model(dict(batch), return_loss=True)
        require(all_finite(output.values()), 'Nonfinite original XR-1 objective')
        torch.testing.assert_close(output['loss'], .5 * output['loss_mse'] + output['loss_freq']
                                   + .5 * output['loss_l1'] + .5 * output['loss_score'], rtol=0, atol=0)
        if verify_aux:
            probe = runner.model.vlm.model.language_model.layers[-1].mlp.down_proj.weight
            for key in ('loss_l1', 'loss_score'):
                value, = torch.autograd.grad(output[key], probe, retain_graph=True)
                require(all_finite([value]) and torch.count_nonzero(value), f'{key} lost its upstream gradient')
        phase('full_weight_b1_backward')
        output['loss'].backward()
        check_model(runner)
        require(all(p.grad is not None and p.grad.dtype == torch.float32 for p in params)
                and all_finite(p.grad for p in params), 'Missing/nonfinite selected FP32 gradient')
        grads.update({name: float(torch.linalg.vector_norm(p.grad)) for name, p in runner.named_parameters()
                      if p.requires_grad})
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        sched.step()
        trainer.global_step += 1
        check_optimizer(opt.state_dict(), trainer.global_step, inventory=inventory, finite=True)
        runner.zero_grad(set_to_none=True)
        return {key: float(loss.detach()) for key, loss in output.items()}

    phase('original_b1_hybrid_muon_first_update')
    first_loss = update(opt, sched, sample[0], verify_aux=True)
    masters = snapshot(runner.named_parameters(), selected=True)
    require(all(any(masters[k] != initial[k] for k in names) for names in inventory['group_order'].values()),
            'Optimizer did not change masters in every route')
    require(snapshot(runner.named_parameters(), selected=False) == frozen, 'Frozen weights changed')

    with tempfile.TemporaryDirectory(dir=prep) as tmp:
        path = Path(tmp) / 'probe.ckpt'
        ck = dict(state_dict=runner.state_dict(), optimizer_states=[opt.state_dict()],
                  lr_schedulers=[sched.state_dict()], global_step=1,
                  # Real Lightning loop serialization/restart is exercised independently
                  # by the bounded fixture. This full-weight probe uses the runner hooks.
                  loops={'fit_loop': {'cpu_probe': True}},
                  **{BINDING_KEY: dict(inputs=inputs, rng=capture_rng())})
        runner.on_save_checkpoint(ck)
        torch.save(ck, path)
        del ck
        phase('full_weight_b1_uninterrupted_second_update')
        loss_a = update(opt, sched, sample[1])
        reference = (loss_a, snapshot(runner.named_parameters(), selected=True),
                     optimizer_hash(opt), sched.state_dict(), capture_rng())
        del opt, sched
        gc.collect()
        phase('full_weight_b1_checkpoint_restore_and_second_update')
        ck = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
        require(check_checkpoint(ck, inputs, resumable=True, finite=True, cuda=False) == 1,
                'Full-weight compact checkpoint failed validation')
        runner._resume_step = 1
        runner.on_load_checkpoint(ck)
        runner.load_state_dict(ck['state_dict'])
        require(snapshot(runner.named_parameters(), selected=True) == masters,
                'Actual Last2 FP32 masters failed exact restoration')
        opt, sched = optimizer()
        opt.load_state_dict(ck['optimizer_states'][0])
        sched.load_state_dict(ck['lr_schedulers'][0])
        restore_saved_rng(ck[BINDING_KEY]['rng'])
        trainer.global_step = 1
        del ck
        loss_b = update(opt, sched, sample[1])
        exact_tree(reference, (loss_b, snapshot(runner.named_parameters(), selected=True),
                               optimizer_hash(opt), sched.state_dict(), capture_rng()))
    require(snapshot(runner.named_parameters(), selected=False) == frozen,
            'Frozen release or auxiliary heads changed during resumed update')
    return dict(first_losses=first_loss, second_losses=loss_b, selected_grad_norms=grads,
                restored_master_sha256=digest(masters), frozen_weights_sha256=digest(frozen))


def qualify(prep):
    from cpu_reference import import_without_liger
    from lightning.pytorch import seed_everything
    from mmengine import DATASETS

    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_available()
            and os.environ.get('SLURM_JOB_ID', '').isdigit(), 'Use the independent CPU allocation')
    require(os.environ.get('WORLD_SIZE', '1') == '1', 'Independent qualification requires one process')
    inputs = identity()
    stage_schedule(prep)
    pop = native_inputs(prep, full_population=True)
    framework = framework_versions()
    processor = processor_identity()
    import_without_liger()
    lr_regression(framework=True)
    lightning_resume(hybrid=True, temp_root=prep)

    os.environ['XR1_FRESH_RUN_ROOT'] = str(prep)
    from tools import run_natural_longrun as longrun
    import mibot.data
    from mibot.models.runner.doosan_fresh_runner import DoosanFreshMotionRunner

    historical = longrun.base
    historical.SOURCE_CONFIG = HERE / 'inherited_config.json'
    variant = profile(2)
    require(digest(historical.motion_settings(variant)) == inputs['motion_config_sha256'],
            'Historical launcher effective settings mismatch')
    model_cfg, datamodule_cfg = historical.build_model_and_data(config(), variant, resume_step=0)
    seed_everything(42, workers=True)
    torch.set_num_threads(max(1, int(os.environ.get('SLURM_CPUS_PER_TASK', '16')) - 4))
    torch.use_deterministic_algorithms(True, warn_only=False)
    dm = DATASETS.build(datamodule_cfg)
    dm.setup('fit')
    require(dm.num_workers == 4 and dm.batch_size == BATCH and dm.prefetch_factor == 2,
            'Production loader config drift')
    sampler = torch.utils.data.DistributedSampler(dm.train_set, num_replicas=1, rank=0, seed=42)
    from itertools import islice
    draws = list(islice(iter(sampler), BATCH))
    phase('production_b24_packing_without_model')
    batch = dm.collate_fn([dm.train_set[i] for i in draws])
    require(batch['action'].shape == (24, 30, 60) and batch['image_grid_thw'].shape == (48, 3)
            and batch['action_segments'].shape == (24, 2)
            and 0 < batch['input_ids'].shape[1] <= 12288, 'Production B24 packing invalid')
    pack = dict(tokens=int(batch['input_ids'].shape[1]), views=48, schedule_positions=draws)
    phase('production_b24_repeat4_objective_fixture')
    fixture = objective(batch['action'], batch['action_mask'], framework=True)
    del batch
    # Distinct real schedule positions; repack each independently via the production collator.
    samples = [dm.collate_fn([dm.train_set[i]]) for i in (draws[0], draws[-1])]
    require(all(x['action'].shape == (1, 30, 60) and x['image_grid_thw'].shape == (2, 3)
                for x in samples), 'Real B1 packing invalid')
    del dm
    gc.collect()
    phase('released_model_loading')
    audit = full_weight_probe(prep, DoosanFreshMotionRunner(model_cfg['params']), samples, inputs)
    receipt = prep / 'cpu_receipt.json'
    write(receipt, dict(schema='xr1-muon48-last2-cpu-v1', inputs=inputs, population=pop,
                        processor_files_sha256=processor, framework=framework, pack=pack, objective_fixture=fixture,
                        audit=audit, job_id=os.environ['SLURM_JOB_ID'], peak_rss_kib=rss(),
                        passed=True, cpu_reference_operators=True, world_size=1, optimizer_updates=3,
                        gradient_tensor_count=len(audit['selected_grad_norms']), full_model_batch=1,
                        packed_batch=24, objective_repeat_batch=96, exact_lightning_resume=True,
                        exact_full_weight_cpu_resume=True, frozen_exact=True, auxiliary_gradient_path=True))
    with receipt.with_suffix('.json.sha256').open('x') as f:
        f.write(f'{sha(receipt)}  {receipt.name}\n')
    phase('complete')


if __name__ == '__main__':
    from operations import require_under
    parser = argparse.ArgumentParser()
    parser.add_argument('prep', type=Path)
    a = parser.parse_args()
    require_under(a.prep, 'preparations')
    a.prep.mkdir(parents=True, exist_ok=False)
    try:
        qualify(a.prep)
    except Exception:
        write(a.prep / 'failure.json', dict(traceback=traceback.format_exc(), peak_rss_kib=rss()))
        raise
