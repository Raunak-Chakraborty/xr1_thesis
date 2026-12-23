"""Bounded regression checks shared by the laptop and independent CPU gate."""
import argparse
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from contract import (BATCH, HERE, PLAN_SHA, REPO, SCHEDULE_SHA, STEPS, config, digest,
                      motion_settings, population, profile, require, stage_schedule, verify_bytes)
from mibot.utils.doosan_motion_focus import MotionFocusPlan
from mibot.utils.doosan_motion_loss import masked_weighted_mean, motion_multipliers
from mibot.utils.doosan_replay import RankOffsetSampler, checkpoint_cursor, make_contract, validate_cursor


def historical_symbol(path, name, *, cls=None, namespace=None):
    """Run the exact checked-in method body when laptop framework imports are unavailable."""
    import ast
    tree = ast.parse(path.read_text())
    body = tree.body if cls is None else next(node.body for node in tree.body
                                               if isinstance(node, ast.ClassDef) and node.name == cls)
    node = next(node for node in body if isinstance(node, ast.FunctionDef) and node.name == name)
    scope = dict(namespace or {})
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), scope)
    return scope[name]


def objective(action=None, mask=None, *, framework=False):
    from torch.nn import functional as F
    if framework:
        from mibot.models.VLA.XR1 import xr1
        flow, choice = xr1.compute_flow_loss, xr1.compute_choice_loss
    else:
        path = REPO / 'xr1/mibot/models/VLA/XR1.py'
        ns = dict(torch=torch, F=F, masked_weighted_mean=masked_weighted_mean)
        flow = historical_symbol(path, 'compute_flow_loss', cls='xr1', namespace=ns)
        choice = historical_symbol(path, 'compute_choice_loss', cls='xr1', namespace=ns)
    g = torch.Generator().manual_seed(620)
    pred = torch.randn(96, 30, 60, generator=g).requires_grad_()
    if action is None:
        action = torch.randn(24, 30, 60, generator=g)
        mask = torch.zeros_like(action, dtype=torch.bool)
        mask[..., :7] = True
        mask[0, 16:] = False
        mask[1, 0, :3] = False
    target = action.float().repeat_interleave(4, dim=0) - torch.randn(pred.shape, generator=g)
    mask = mask.bool().repeat_interleave(4, dim=0)
    weights = torch.ones_like(pred)
    focus = motion_multipliers(mask, prefix_length=0, profile=(2., 1.25, .75))
    manual = torch.ones_like(pred)
    manual[:, :5, :6] = 2.
    manual[:, 5:10, :6] = 1.25
    manual[:, 10:, :6] = .75
    require(torch.equal(focus, manual), 'Motion reweighting changed')
    args = SimpleNamespace(freq_excluded_dims=[17, 18, 19], n_choices=5)
    mse, fft = flow(args, pred, target, mask, weights, focus)
    valid = mask[:, -1].any(dim=1)
    frequency = (torch.fft.rfft(pred, dim=1) - torch.fft.rfft(target, dim=1)).abs()
    fm = mask[valid, :frequency.shape[1]].clone()
    fm[:, :, [17, 18, 19]] = False
    ref = .5 * (((pred - target).square() * manual)[mask].sum() / manual[mask].sum()) + frequency[valid][fm].mean()
    actual = .5 * mse + fft
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    grad = torch.autograd.grad(actual, pred)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(ref, pred)[0], rtol=0, atol=0)
    require(torch.isfinite(grad).all() and grad.abs().sum() > 0, 'No finite objective gradient')
    # Frozen interfaces still transmit the winner and scoring losses upstream.
    hidden = torch.randn(4, 8, generator=g).requires_grad_()
    frozen_action = torch.nn.Linear(8, 5*60).requires_grad_(False)
    frozen_score = torch.nn.Linear(8, 5).requires_grad_(False)
    target_choice = torch.randn(3, 60, generator=g)
    choice_mask = torch.zeros_like(target_choice, dtype=torch.bool)
    choice_mask[:, :7] = True
    y, z = choice(args, frozen_action(hidden[:3]), frozen_score(hidden[3:]),
                  target_choice, choice_mask, torch.tensor([3]))
    for scalar, rows in ((y, slice(0, 3)), (z, slice(3, 4))):
        upstream = torch.autograd.grad(scalar, hidden, retain_graph=True)[0]
        require(torch.isfinite(upstream).all() and upstream[rows].abs().sum() > 0,
                'Frozen auxiliary head cut its upstream gradient')
    (.5*y + .5*z).backward()
    require(all(p.grad is None for head in (frozen_action, frozen_score) for p in head.parameters()),
            'Auxiliary heads unexpectedly got gradients')
    return {'loss': float(actual.detach()), 'gradient_norm': float(grad.norm()), 'shape': list(pred.shape)}


def sampler(root, schedule, manifest, *, check_table=False):
    verify_bytes(schedule, SCHEDULE_SHA)
    verify_bytes(manifest, PLAN_SHA)
    plan = MotionFocusPlan(manifest.parent)
    require(Path(schedule).resolve() == manifest.with_name('sample_global_indices.npy').resolve(),
            'Use adjacent frozen schedule and motion manifest')
    pop = population(root, plan)
    base = torch.utils.data.DistributedSampler(range(len(plan.indices)), num_replicas=1, rank=0, seed=42)
    positions = list(iter(base))
    contract = make_contract(data_horizon=STEPS, batch_size=BATCH, world_size=1,
                             sampler_seed=42, num_workers=4)
    if check_table:
        from mibot.data.datasets.doosan_json_dataset import FrameSampleTable
        names = [root / record['relative_episode'] for record in plan.records.values()]
        counts = [record['num_frames'] for record in plan.records.values()]
        table = FrameSampleTable(names, counts, plan.indices.tolist())
    for step in (0, 1, 2000, 24001, 48000, 48283):
        offset = validate_cursor(checkpoint_cursor(contract, step), contract, checkpoint_step=step)
        sampler = RankOffsetSampler(base, offset, batch_size=BATCH)
        from itertools import islice
        verify = list(islice(iter(sampler), BATCH))
        require(verify == positions[offset:offset+BATCH] and len(sampler) == len(positions) - offset,
                'Consumed schedule suffix mismatch')
        if check_table:
            from bisect import bisect_right
            starts = [record['global_offset'] for record in plan.records.values()]
            for pos in verify:
                frame = int(plan.indices[pos])
                episode = bisect_right(starts, frame)-1
                require(table[pos] == {'file': names[episode], 'frame_index': frame - starts[episode]},
                        'Schedule slot-to-frame mapping drift')
        if step == 0:
            print('first packed batch mapped global frames', plan.indices[verify].tolist())
    print('frozen schedule/population', pop)


def lr_regression(*, framework):
    if framework:
        from mibot.models.runner.doosan_fresh_runner import cosine_factor
    else:
        import math
        cosine_factor = historical_symbol(REPO / 'xr1/mibot/models/runner/doosan_fresh_runner.py',
                                         'cosine_factor', namespace=dict(math=math))
    index = (0, 1, 499, 500, 48000, STEPS)
    expected = (.1, .1018, .9982, 1, 1.8754902542191215e-05/7.5e-5, .25)
    for step, value in zip(index, expected, strict=True):
        require(abs(cosine_factor(step, 500, STEPS) - value) < 1e-14, f'Historical LR drift at {step}')
    require(digest(motion_settings(1)) == '1587c7d02680788130e08c76b6e0da2d29b1aa140f54ed2656fe5bf9a0be05d7',
            'Original Last1 effective motion settings drift')
    print('historical LR anchors', dict(zip(index, expected)))


def exact_tree(a, b):
    if isinstance(a, torch.Tensor):
        require(a.dtype == b.dtype and torch.equal(a, b), 'Tensor differs after resume')
    elif isinstance(a, dict):
        require(a.keys() == b.keys(), 'State keys differ after resume')
        for key in a:
            exact_tree(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        require(len(a) == len(b), 'State sequence length differs after resume')
        for x, y in zip(a, b):
            exact_tree(x, y)
    else:
        require(a == b, 'Scalar differs after resume')


def launcher_regression(schedule, temp_root):
    with TemporaryDirectory(dir=temp_root) as tmp:
        root = Path(tmp)
        stage_schedule(root, schedule)
        os.environ['XR1_FRESH_RUN_ROOT'] = str(root)
        from tools import run_natural_longrun as longrun
        from tools import run_motion_muon_longrun as last1
        require(longrun.base.PROFILE_NAMES[last1.MODEL] == profile(1), 'Last1 wrapper defaults changed')
        longrun.base.SOURCE_CONFIG = HERE / 'inherited_config.json'
        effective = []
        for n in (1, 2):
            p = profile(n)
            model, data = longrun.base.build_model_and_data(config(), p, 0)
            require(model.type == 'DoosanFreshMotionRunner' and data.params.max_steps == STEPS,
                    'Historical launcher override drift')
            params = model.to_dict()['params']
            require('optimizer' not in params and 'scheduler' not in params
                    and params['motion_experiment'] == motion_settings(n)
                    and params['compact_fp32'].pop('last_n') == n
                    and params['model']['motion_focus_loss'] == dict(first_5=2., next_5=1.25, remaining_20=.75),
                    'Model overrides differ from historical run')
            del params['motion_experiment']
            effective.append((params, data.to_dict()))
        require(effective[0] == effective[1], 'Unexpected Last1-to-Last2 recipe difference')
    print('effective Lightning model/data override comparison: only scope and identity changed')


def archived_restore(base, path):
    """Audit the original balanced Last2 actual saved moments and restore all masters."""
    from checkpoint import check_masters, check_optimizer
    from contract import BASE_SHA, read
    from inventory import check_model, model_from_metadata
    from mibot.models.runner.doosan_fresh_runner import install_motion_partial_state
    from mibot.utils.doosan_last_n import apply_last_n_policy

    verify_bytes(base, BASE_SHA)
    verify_bytes(path, '15ca4b2497b325fb4e2a197e69bddac503e8dbb321281401513053f98b5194c1')
    historical = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    inv = read(HERE / 'inventory.json')['last2']
    meta = historical['xr1_motion_compact']
    require(historical['global_step'] == 1000 and historical['lr_schedulers'][0]['last_epoch'] == 1000
            and meta['optimizer_kind'] == 'hybrid_muon' and meta['routing_sha256'] == inv['routing']['sha256']
            and meta['selected_keys_sha256'] == inv['selected_keys_sha256']
            and meta['initialization']['last_n'] == 2, 'Original balanced Muon Last2 checkpoint identity changed')
    state = historical['state_dict']
    check_masters(state, inv, finite=True)
    check_optimizer(historical['optimizer_states'][0], 1000, inventory=inv, finite=True,
                    peaks=(7.5e-5, 1.e-5, 1.e-5), horizon=5000)
    raw = torch.load(base, map_location='meta', mmap=True, weights_only=False)['module']
    model = model_from_metadata(raw, materialize=state)
    apply_last_n_policy(model.model, 2)
    check_model(model)
    install_motion_partial_state(model, state)
    model.load_state_dict(state)
    exact_tree(model.state_dict(), state)
    print('archived Job 5692780: all 79 FP32 masters restored, all Muon/AdamW moment slots checked')


def lightning_resume(*, hybrid, temp_root):
    from lightning.pytorch import Callback, LightningModule, Trainer, seed_everything
    from lightning.pytorch.callbacks import ModelCheckpoint
    from mibot.data.datamodule.doosan_datamodule import ReplayDataLoader, shutdown_loader
    from mibot.models.runner.doosan_fresh_runner import cosine_factor, install_motion_partial_state
    from mibot.utils.doosan_fresh_optimizer import create_motion_optimizer
    from checkpoint import capture_rng, check_committed_loop, keep_epoch_open, restore_saved_rng

    batch, horizon, stop = 2, 10, 7
    replay = make_contract(data_horizon=horizon, batch_size=batch, world_size=1, sampler_seed=42)
    all_draws = torch.arange(horizon*batch)

    class Fixture(LightningModule):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.dit = torch.nn.Module()
            self.model.dit.layers = torch.nn.ModuleDict({'35': torch.nn.Linear(4, 4)})
            self.model.state_projector = torch.nn.Linear(4, 4, bias=False)
            self.frozen = torch.nn.Linear(4, 4).bfloat16().requires_grad_(False)
            with torch.no_grad():
                self.frozen.weight.fill_(.25)
                self.frozen.bias.zero_()
            self.draws = []
            install_motion_partial_state(self, [n for n, p in self.named_parameters() if p.requires_grad])

        def training_step(self, x, _):
            self.draws += x.tolist()
            noise = torch.randn(batch, 4) + random.random() + float(np.random.random())
            out = self.model.dit.layers['35'](noise) + self.model.state_projector(noise)
            return (out * x[:, None]).square().mean()

        def configure_optimizers(self):
            opt, _ = create_motion_optimizer(self.named_parameters(), last_n=2,
                                             kind='hybrid_muon' if hybrid else 'adamw_control',
                                             adamw_lr=2e-5, muon_lr=7.5e-5)
            scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: cosine_factor(step, 500, STEPS))
            return dict(optimizer=opt, lr_scheduler=dict(scheduler=scheduler, interval='step'))

        def on_save_checkpoint(self, ck):
            keep_epoch_open(ck, horizon)
            ck['cursor'] = checkpoint_cursor(replay, self.global_step)
            ck['rng'] = capture_rng()

        def on_load_checkpoint(self, ck):
            require(validate_cursor(ck['cursor'], replay, checkpoint_step=ck['global_step']) == stop*batch,
                    'Consumed checkpoint cursor drift')
            self.pending = ck['rng']

        def on_train_start(self):
            require(self.current_epoch == 0, f'Lightning restarted at epoch {self.current_epoch}')
            if hasattr(self, 'pending'):
                restore_saved_rng(self.pending)

    class Stop(Callback):
        def on_train_batch_end(self, trainer, *args):
            if trainer.global_step == stop:
                trainer.should_stop = True

    def execute(path, *, interrupt=False, resume=None):
        seed_everything(42 if resume is None else 177, workers=True)
        model = Fixture()
        frozen = {name: p.detach().clone() for name, p in model.frozen.named_parameters()}
        base = torch.utils.data.DistributedSampler(all_draws, num_replicas=1, rank=0, seed=42)
        loader = ReplayDataLoader(all_draws, batch_size=batch,
                                  sampler=RankOffsetSampler(base, stop*batch if resume else 0, batch_size=batch),
                                  num_workers=0, generator=torch.Generator().manual_seed(42))
        periodic = ModelCheckpoint(dirpath=path.parent/('reference' if path.stem == 'uninterrupted' else 'numbered'),
                                   filename='motion-{step:06d}',
                                   auto_insert_metric_name=False, every_n_train_steps=2, save_top_k=-1)
        trainer = Trainer(accelerator='cpu', devices=1, max_steps=horizon, use_distributed_sampler=False,
                          logger=False, enable_checkpointing=True, enable_progress_bar=False,
                          enable_model_summary=False, gradient_clip_val=1.,
                          callbacks=[Stop(), periodic] if interrupt else [periodic])
        try:
            trainer.fit(model, train_dataloaders=loader, ckpt_path=resume)
            trainer.save_checkpoint(path, weights_only=False)
            require(trainer.global_step == (stop if interrupt else horizon), 'Incorrect completed steps')
            exact_tree(frozen, dict(model.frozen.named_parameters()))
            return model.draws, torch.load(path, weights_only=True)
        finally:
            shutdown_loader(loader, getattr(loader, '_iterator', None))

    with TemporaryDirectory(dir=temp_root) as temp:
        path = Path(temp)
        full_draws, a = execute(path/'uninterrupted.ckpt')
        seen_before, graceful = execute(path/'stop.ckpt', interrupt=True)
        check_committed_loop(graceful, resumable=True)
        for step in (2, 4, 6):
            milestone = torch.load(path/'numbered'/f'motion-{step:06d}.ckpt', weights_only=True)
            require(milestone['global_step'] == step, 'Periodic checkpoint step mismatch')
            check_committed_loop(milestone, resumable=False)
        seen_after, b = execute(path/'resumed.ckpt', resume=path/'stop.ckpt')
        check_committed_loop(a, resumable=False)
        check_committed_loop(b, resumable=False)
        require(full_draws == seen_before + seen_after and len(full_draws) == horizon*batch,
                'Lightning resume skipped or duplicated consumption')
        for key in ('global_step', 'state_dict', 'optimizer_states', 'lr_schedulers', 'cursor', 'rng'):
            exact_tree(a[key], b[key])
    print(f'exact Lightning cursor / FP32 masters / optimizer / scheduler / RNG hybrid={hybrid}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-root', type=Path, required=True)
    parser.add_argument('--schedule-dir', type=Path, required=True)
    parser.add_argument('--framework', action='store_true', help='also run Lightning regression')
    parser.add_argument('--hybrid', action='store_true', help='require pinned Muon for Lightning regression')
    parser.add_argument('--archived-base', type=Path)
    parser.add_argument('--archived-muon', type=Path)
    a = parser.parse_args()
    require(not torch.cuda.is_available(), 'CPU fixtures require CUDA hidden')
    if a.framework:
        from cpu_reference import import_without_liger
        import_without_liger()
    torch.set_num_threads(2)
    print('B24 x repeat4 objective', objective(framework=a.framework))
    lr_regression(framework=a.framework)
    sampler(a.train_root, a.schedule_dir/'sample_global_indices.npy',
            a.schedule_dir/'motion_focus_manifest.json', check_table=a.framework)
    if a.framework:
        temp_root = Path(os.environ.get('TMPDIR', HERE))
        launcher_regression(a.schedule_dir/'sample_global_indices.npy', temp_root)
        lightning_resume(hybrid=a.hybrid, temp_root=temp_root)
    if a.archived_muon:
        require(a.framework and a.archived_base, 'Archived restore requires framework and released base metadata')
        archived_restore(a.archived_base, a.archived_muon)
