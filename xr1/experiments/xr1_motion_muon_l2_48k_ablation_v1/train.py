"""The historical long run using its existing Last2 Hybrid Muon support."""
import os
import re
from pathlib import Path
import time

from contract import (BATCH, HERE, NAME, STEPS, config, framework_versions, identity, native_inputs, processor_identity, profile,
                      require, sha, write, read)
from checkpoint import (BINDING_KEY, all_finite, capture_rng, check_checkpoint, check_optimizer,
                        keep_epoch_open, restore_saved_rng, scheduler_state)
from inventory import check_model
from mibot.utils.doosan_replay import RankOffsetSampler


class Last2Run:
    def __init__(self, prep, segment):
        from operations import receipt, require_under
        require_under(prep, 'preparations')
        self.inputs = identity()
        self.cpu = receipt(prep, self.inputs)
        self.segment = segment.resolve(strict=True)
        self.stop_marker = self.segment / 'STOP_REQUESTED'
        run = Path(os.environ['XR1_FRESH_RUN_ROOT'])
        require_under(run, 'runs')
        self.root = run.resolve(strict=True)
        require(self.segment.parent == self.root / 'segments', 'Unexpected segment path')

    def check_start(self, ckpt, step, target):
        import torch
        runfile = self.root / 'run.json'
        expected = dict(inputs=self.inputs, cpu_receipt_sha256=self.cpu['sha256'])
        if ckpt is None:
            write(runfile, expected)
        else:
            require(read(runfile) == expected, 'Run preparation identity changed')
            matches = [read(p) for p in sorted(self.root.glob('segments/*/final_receipt.json'))]
            require(matches, 'No verified graceful parent checkpoint')
            latest = max(matches, key=lambda x: x['global_step'])
            require(latest['global_step'] == step and Path(latest['checkpoint']).resolve() == ckpt
                    and latest['sha256'] == sha(ckpt) and latest['inputs'] == self.inputs,
                    'Resume requires latest verified graceful checkpoint from this run')
            with_ckpt = torch.load(ckpt, map_location='cpu', mmap=True, weights_only=False)
            check_checkpoint(with_ckpt, self.inputs, resumable=True, finite=True)
            for path in (target / 'checkpoints').glob('motion-*.ckpt'):
                match = re.fullmatch(r'motion-(\d{6})(?:-graceful)?\.ckpt', path.name)
                require(match and int(match[1]) <= step, f'Unexpected checkpoint beyond resume: {path}')

    def callback(self):
        import torch
        from lightning.pytorch.callbacks import Callback

        run = self

        class HealthAndReplay(Callback):
            def on_save_checkpoint(self, trainer, pl_module, checkpoint):
                keep_epoch_open(checkpoint, STEPS)
                checkpoint[BINDING_KEY] = dict(inputs=run.inputs, rng=capture_rng())

            def on_load_checkpoint(self, trainer, pl_module, checkpoint):
                self.pending_rng = checkpoint[BINDING_KEY]['rng']

            def on_train_start(self, trainer, pl_module):
                self.inventory = check_model(pl_module)
                require(pl_module.model.training_repeat == 4 and pl_module.model.num_steps == 5
                        and pl_module.model.action_shape == (30, 60), 'XR-1 runtime shape/repeat drift')
                self.initial = self.previous = int(trainer.global_step)
                loader = trainer.train_dataloader
                sampler = loader.sampler
                require(isinstance(sampler, RankOffsetSampler) and sampler.offset == BATCH * self.initial
                        and sampler.base.seed == 42 and sampler.base.num_replicas == 1
                        and loader.batch_size == BATCH and loader.num_workers == 4
                        and trainer.current_epoch == 0 and len(loader) == STEPS, 'Actual sampler shifted')
                check_optimizer(trainer.optimizers[0].state_dict(), self.initial, inventory=self.inventory)
                scheduler_state(trainer.lr_scheduler_configs[0].scheduler.state_dict(), self.initial)
                if self.initial:
                    restore_saved_rng(self.pending_rng)
                    del self.pending_rng
                torch.cuda.reset_peak_memory_stats()
                self.started = time.monotonic()
                print(f'XR1_LAST2_START step={self.initial} sample_offset={sampler.offset}', flush=True)

            def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
                require(batch['action'].shape == (BATCH, 30, 60)
                        and batch['image_grid_thw'].shape == (2 * BATCH, 3)
                        and batch['action_segments'].shape == (BATCH, 2),
                        'Production packing dropped a sample or camera')

            def on_before_optimizer_step(self, trainer, pl_module, optimizer):
                if trainer.global_step < 64 or trainer.global_step == self.initial:
                    selected = [p for p in pl_module.parameters() if p.requires_grad]
                    require(all(p.grad is not None and p.grad.dtype == torch.float32 for p in selected),
                            'Missing FP32 selected gradient')
                    require(all_finite(p.grad for p in selected), 'Nonfinite gradient')
                    check_model(pl_module)

            def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
                step = int(trainer.global_step)
                require(step == self.previous + 1, 'Skipped or repeated optimizer update')
                self.previous = step
                if step <= 64 or step == self.initial + 1:
                    loss_keys = ('loss', 'loss_mse', 'loss_freq', 'loss_l1', 'loss_score')
                    require(all_finite(outputs[key] for key in loss_keys), 'Nonfinite training loss')
                    check_optimizer(trainer.optimizers[0].state_dict(), step,
                                    inventory=self.inventory, finite=True)
                    require(all_finite(pl_module.state_dict().values()), 'Nonfinite selected weights')
                    scheduler_state(trainer.lr_scheduler_configs[0].scheduler.state_dict(), step)
                if step in (self.initial + 1, 64) or step % 100 == 0:
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - self.started
                    rate = (step - self.initial) / elapsed
                    info = dict(step=step, consumed=BATCH * step, updates_s=rate,
                                seconds_remaining=(STEPS - step) / rate,
                                peak_allocated=torch.cuda.max_memory_allocated(),
                                peak_reserved=torch.cuda.max_memory_reserved())
                    import json
                    print('XR1_LAST2_PROGRESS=' + json.dumps(info, sort_keys=True), flush=True)
                    if step == 64:
                        write(run.root / 'first64.json', info | {'inputs': run.inputs})

        return HealthAndReplay()

    def finalize(self, final, result):
        import torch
        ck = torch.load(final, map_location='cpu', mmap=True, weights_only=False)
        require(check_checkpoint(ck, self.inputs, finite=True) == result['global_step'],
                'Graceful checkpoint verification failed')
        numbered = set(final.parent.glob('motion-??????.ckpt'))
        require(numbered == {final.parent / f'motion-{step:06d}.ckpt'
                              for step in range(2000, result['global_step'] + 1, 2000)},
                'Numbered checkpoint coverage differs from completed milestones')
        result.update(schema='xr1-muon48-last2-final-v1', inputs=self.inputs,
                      cpu_receipt_sha256=self.cpu['sha256'])
        return self.segment / 'final_receipt.json'


def main():
    from tools import run_natural_longrun as historical
    from mibot.models.runner.doosan_fresh_runner import _hash_config

    run = Last2Run(Path(os.environ['XR1_LAST2_PREP']), Path(os.environ['XR1_LAST2_SEGMENT']))
    native_inputs(run.root, full_population=True)
    require(framework_versions() == run.cpu['framework']
            and processor_identity() == run.cpu['processor_files_sha256'],
            'GPU environment differs from the independent CPU receipt')
    historical.base.SOURCE_CONFIG = HERE / 'inherited_config.json'
    conf = config()
    require(conf['model']['params']['model'] == read(HERE / 'recipe.json')['architecture'],
            'Inherited architecture drift')
    p = profile(2)
    require(historical.base.PROFILE_NAMES['balanced_muon_l2']['last_n'] == 2, 'Last2 support missing')
    historical.base.PROFILE_NAMES[NAME] = p
    historical.MODEL = NAME
    require(_hash_config(historical.base.motion_settings(p)) == run.inputs['motion_config_sha256'],
            'Actual historical launcher overrides diverged')
    historical.main(hooks=run)


if __name__ == '__main__':
    main()
