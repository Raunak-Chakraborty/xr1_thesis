"""Independent CLAIX CPU gate with production packing and released B1 backward."""
import argparse
import gc
import hashlib
import os
from pathlib import Path
import random
import resource
import shutil
import sys
import traceback

import numpy as np
import torch

from checkpoint import check_optimizer, finite, payload, save
from contract import BASE, CPU_SCHEMA, HPC, NAME, RECIPE, TRAIN, environment, identity, require, sha, stats, write_receipt
from model import GROUPS, build, check_model, configure_optimizer, configure_scheduler, lr_factor
from population import bind_audited_split

SCHEDULE_SHA = '7e5092bee2cbf68062beaadf4fded27bf3b566bb8d38afb9f99e9c1c09084a5d'


def seed():
    random.seed(RECIPE['seed'])
    np.random.seed(RECIPE['seed'])
    torch.manual_seed(RECIPE['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def phase(label):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f'NATIVE_CPU {label} peak_rss_kib={peak}', flush=True)
    return peak


def tensor_hash(p):
    data = p.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(memoryview(data)).hexdigest()


def snapshot(wrapper, selected):
    return {n: tensor_hash(p) for n, p in wrapper.named_parameters() if p.requires_grad == selected}


def full_probe(directory, collator, samples, observations, binding):
    from conditioning_probe import qualify_released_conditioning
    from inference import decode, load_offline, pack
    from objective import component_gradients, update

    phase('load_released_full_model')
    wrapper = build(BASE, 'cpu', verify_hash=False).train()
    inventory = check_model(wrapper)
    require(inventory['total_tensors'] == 91 and inventory['total_elements'] == 331487744,
            'Native inventory differs from approved scope')
    frozen = snapshot(wrapper, False)
    initial = snapshot(wrapper, True)
    cfg = stats()

    phase('released_layerwise_row_alone_and_dense_conditioning')
    conditioning = qualify_released_conditioning(wrapper.model, collator, samples, observations, cfg, directory=directory)
    check_model(wrapper)
    require(snapshot(wrapper, False) == frozen and snapshot(wrapper, True) == initial,
            'FP32 CPU oracle did not restore the exact original model weights')
    require(len(conditioning['train_infer_layers']) == 36, 'Missing released cache layers')
    write_receipt(directory / 'conditioning.json', conditioning)
    wrapper.train()
    full, short = [collator([item]) for item in samples[:2]]
    phase('released_weighted_component_gradients')
    seed()
    gradients = component_gradients(wrapper, full, lambda label: phase('gradient_' + label))
    write_receipt(directory / 'weighted_gradients.json', gradients)
    gc.collect()

    phase('released_B1_partial_and_full_optimizer_updates')
    opt = configure_optimizer(wrapper)
    sched = configure_scheduler(opt)
    check_optimizer(opt.state_dict(), 0)
    require(lr_factor(0) == .1 and lr_factor(500) == 1 and lr_factor(RECIPE['steps']) == .25,
            'Warmup/cosine anchors differ')
    updates = []
    before = initial
    for step, batch in enumerate((short, full), 1):
        used = {g['group_name']: g['lr'] for g in opt.param_groups}
        losses = update(wrapper, opt, sched, batch, 'cpu', gate=True, probe=True)
        check_optimizer(opt.state_dict(), step, inventory=inventory, check_finite=True)
        require(finite(p for p in wrapper.parameters() if p.requires_grad), 'Nonfinite FP32 master after update')
        require(sched.last_epoch == step and sched.get_last_lr() == [g['lr'] for g in opt.param_groups],
                'Scheduler and optimizer learning rates differ')
        after = snapshot(wrapper, True)
        changed = {g: sum(after[n] != before[n] for n in inventory['group_order'][g]) for g in GROUPS}
        require(all(changed.values()), 'At least one optimizer route left every master unchanged')
        before = after
        updates.append(dict(step=step, losses=losses, changed_tensors=changed, lr_used=used,
                            lr_next={g['group_name']: g['lr'] for g in opt.param_groups},
                            valid_steps=int(batch['vlm_action_actual_length'][0])))
    require(snapshot(wrapper, False) == frozen, 'Frozen released bytes changed after updates')

    phase('durable_checkpoint_and_fresh_offline_restore')
    path = directory / 'probe-000002.ckpt'
    slots = sum(t.numel() for slot in opt.state.values() for t in slot.values())
    require(shutil.disk_usage(directory).free > int(4 * (slots + inventory['total_elements']) * 1.05),
            'Insufficient space for the durable CPU qualification checkpoint')
    checksum = save(path, payload(wrapper, opt, sched, binding, 2))
    inference = pack(collator, samples[0]['messages'][:2], observations[0], cfg)
    noise = torch.randn(inference['action'].shape, generator=torch.Generator().manual_seed(483))
    wrapper.eval()
    with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
        expected = wrapper.model.generate(dict(inference), inference_noise=noise)
    del opt, sched, wrapper
    gc.collect()

    wrapper = load_offline(BASE, path, binding, 2, checksum, 'cpu', verify_base=False)
    require(snapshot(wrapper, True) == after and snapshot(wrapper, False) == frozen,
            'Restored FP32 masters or frozen released weights differ')
    with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
        predicted = wrapper.model.generate(dict(inference), inference_noise=noise)
    torch.testing.assert_close(predicted, expected, rtol=0, atol=0)
    require(torch.isfinite(predicted).all() and not predicted[..., 6:].count_nonzero(),
            'Offline inference output is nonfinite or uses inactive axes')
    motion = decode(predicted[0].float().numpy(), observations[0], cfg)
    require(set(motion) == {'delta_tcp_pos', 'delta_tcp_rotvec'}
            and all(x.shape == (30, 3) and np.isfinite(x).all() for x in motion.values()),
            'Offline native motion decode differs')
    return dict(updates=updates, optimizer_updates=len(updates), frozen_exact=True, trainable_tensors=len(after),
                trainable_parameters=inventory['total_elements'], full_model_batch=1,
                output_gradient_masks=True, weighted_gradient_components=list(gradients),
                conditioning_layers=len(conditioning['train_infer_layers']),
                released_fp32_reference_verified=conditioning['released_fp32_reference_verified'],
                bf16_cache_rms_within_limit=conditioning['bf16_cache_rms_within_limit'],
                precision_oracle_weights_restored=True,
                optimizer_routing_sha256=inventory['routing_sha256'], selected_masters_exact=True,
                offline_prediction_exact=True, offline_decode=True, checkpoint=dict(file=path.name, sha256=checksum),
                selected_master_hashes=after, frozen_parameter_count=len(frozen))


def qualify(directory):
    from cpu_reference import import_without_liger

    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_available()
            and os.environ.get('SLURM_JOB_ID', '').isdigit(), 'Use the independent CLAIX CPU allocation')
    seed()
    torch.set_num_threads(max(1, int(os.environ.get('SLURM_CPUS_PER_TASK', 16)) - 4))
    version = environment() | {'python': sys.version}
    pop = bind_audited_split(TRAIN, 'train', claix=True)
    import_without_liger()
    from data import NativeTrainingDataset, TrainingCollator, draw, loader, schedule_identity, verify_row_association
    from inference import Observation
    from objective import objective_fixture
    from mibot.data.datamodule.doosan_datamodule import shared_memory_budget, shutdown_loader
    from mibot.utils.doosan_native_conditioning import row_geometry
    from mibot.utils.doosan_native_tcp import steps_at

    dataset = NativeTrainingDataset(TRAIN, pop)
    schedule = schedule_identity(dataset)
    require(schedule == SCHEDULE_SHA, 'Uniform sample stream differs from qualified identity')
    collate = TrainingCollator()
    phase('actual_zip_cache_B24_ordered_workers_and_processor')
    stream = loader(dataset, collate)
    iterator = iter(stream)
    try:
        batch = next(iterator)
    finally:
        shutdown_loader(stream, iterator)
    chosen = [draw(dataset, i) for i in range(RECIPE['batch'])]
    require(batch['action'].shape == (24, 30, 60), 'Production B24 packing failed')
    batch_bytes = sum(x.numel() * x.element_size() for x in batch.values() if isinstance(x, torch.Tensor))
    shm = shared_memory_budget(batch_bytes, workers=RECIPE['workers'], prefetch_factor=RECIPE['prefetch'])
    verify_row_association(batch, (collate([dataset[i]]) for i in range(RECIPE['batch'])))
    pack = dict(batch=24, cameras=int(batch['image_grid_thw'].shape[0]), draws=chosen,
                row_geometry=row_geometry(batch), bytes=batch_bytes, shm=shm, row_association_exact=True,
                augmentation_contract=RECIPE['augmentation_contract'], draw_ordinals=list(range(RECIPE['batch'])))
    print('NATIVE_CPU_B24', pack, flush=True)
    # The first production batch is always qualified unmodified. Use a short
    # actual eligible prefix for the masks even if it falls in a later batch.
    short_offsets = torch.where(~batch['action_mask'][:, -1, 0].bool())[0].tolist()
    full_offsets = torch.where(batch['action_mask'][:, -1, 0].bool())[0].tolist()
    require(full_offsets, 'Production B24 has no complete window for frequency loss')
    full = full_offsets[0]
    chosen_lengths = {batch['native_row_lengths'][full]}
    full_episode = chosen[full][0]
    short = next((i for i in short_offsets if batch['native_row_lengths'][i] not in chosen_lengths
                  and chosen[i][0] != full_episode), None)
    if short is None:
        for i in range(RECIPE['batch'], len(dataset)):
            episode, frame = draw(dataset, i)
            if episode != full_episode and steps_at(dataset._read_json(str(TRAIN / episode)), frame) < 30:
                short_len, = collate([dataset[i]])['native_row_lengths']
                if short_len not in chosen_lengths:
                    short = i
                    break
        require(short is not None, 'No unequal short window in the frozen schedule')
        chosen_lengths.add(short_len)
    else:
        chosen_lengths.add(batch['native_row_lengths'][short])
    short_episode, _ = draw(dataset, short)
    other = next((i for i, draw_id in enumerate(chosen) if draw_id[0] not in (full_episode, short_episode)
                  and batch['native_row_lengths'][i] not in chosen_lengths), None)
    if other is None:
        for i in range(RECIPE['batch'], len(dataset)):
            episode, _ = draw(dataset, i)
            if episode not in (full_episode, short_episode):
                length, = collate([dataset[i]])['native_row_lengths']
                if length not in chosen_lengths:
                    other = i
                    break
        require(other is not None, 'No third distinct episode and row length in the frozen schedule')
    if not short_offsets:
        batch = collate([dataset[j] for j in range(23)] + [dataset[short]])
    phase('B24_repeat4_objective')
    fixture = objective_fixture(batch)
    del batch, stream, iterator

    offsets = (full, short, other)
    pack['probe_draw_ordinals'] = list(offsets)
    pack['probe_draws'] = [draw(dataset, j) for j in offsets]
    samples = [dataset[j] for j in offsets]
    observations = [Observation.from_episode(dataset._read_json(str(TRAIN / e)), f) for e, f in pack['probe_draws']]
    del dataset
    gc.collect()
    binding = dict(identity=identity(), population=pop, schedule_sha256=schedule)
    write_receipt(directory / 'data_objective.json', dict(pack=pack, objective=fixture, binding=binding))
    audit = full_probe(directory, collate, samples, observations, binding)
    # Preserve all completed tests even if a deferred numerical gate failed.
    write_receipt(directory / 'full_model_diagnostics.json', audit)
    require(audit['released_fp32_reference_verified'] and audit['bf16_cache_rms_within_limit'],
            'Deferred precision qualification failed; inspect full conditioning and gradient receipts')
    artifacts = {name: sha(directory / name) for name in ('weighted_gradients.json', 'conditioning.json')}
    write_receipt(directory / 'cpu_receipt.json', dict(schema=CPU_SCHEMA, passed=True,
                  job_id=os.environ['SLURM_JOB_ID'], binding=binding, framework=version,
                  peak_rss_kib=phase('PASS'), pack=pack, objective=fixture, full_model=audit,
                  qualification_artifacts=artifacts, cpu_reference_operators=True))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('directory', type=Path)
    args = p.parse_args()
    require(args.directory.resolve().parent == (HPC / 'preparations' / NAME).resolve(),
            'Use a fresh native preparation directory')
    args.directory.mkdir(exist_ok=False)
    try:
        qualify(args.directory)
    except Exception:
        write_receipt(args.directory / 'failure.json', dict(traceback=traceback.format_exc(),
                                                           peak_rss_kib=phase('FAIL')))
        raise
