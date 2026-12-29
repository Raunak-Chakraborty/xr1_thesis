"""Single-H100 fresh native run. One consumed B24 per completed optimizer update."""
import argparse
import json
import os
from pathlib import Path
import sys
import shutil
import statistics
import time
import traceback
from unittest.mock import patch

import torch

from checkpoint import check_optimizer, finite, payload, save
from contract import BASE, CPU_SCHEMA, HERE, HPC, NAME, RECIPE, TRAIN, environment, identity, read, receipt, require, sha, write, write_receipt
from model import build, configure_optimizer, configure_scheduler
from qualify import SCHEDULE_SHA, seed


def cpu_gate(prep):
    p = prep / 'cpu_receipt.json'
    result = receipt(p)
    require(prep.resolve().parent == (HPC / 'preparations' / NAME).resolve()
            and result['schema'] == CPU_SCHEMA and result['passed'] is True
            and result['binding']['identity'] == identity() and result['pack']['batch'] == 24
            and result['binding']['schedule_sha256'] == SCHEDULE_SHA and result['pack']['cameras'] == 48
            and result['objective']['repeat_batch'] == 96
            and result['objective']['partial_only_fft_zero'] is True,
            'Independent native CPU gate required')
    full = result['full_model']
    require(full['full_model_batch'] == 1 and full['optimizer_updates'] == 2 and full['conditioning_layers'] == 36
            and full['trainable_tensors'] == 91 and full['trainable_parameters'] == 331487744
            and full['optimizer_routing_sha256'] == read(HERE / 'inventory.json')['routing_sha256']
            and all(full[key] is True for key in ('frozen_exact', 'output_gradient_masks',
                                                  'selected_masters_exact', 'offline_prediction_exact', 'offline_decode',
                                                  'released_fp32_reference_verified', 'bf16_cache_rms_within_limit',
                                                  'precision_oracle_weights_restored')),
            'Incomplete full-weight CPU qualification')
    artifacts = {name: receipt(prep / name) for name in ('weighted_gradients.json', 'conditioning.json')}
    require(result['qualification_artifacts'] == {name: sha(prep / name) for name in artifacts}
            and set(artifacts['weighted_gradients.json']) == {'flow_mse', 'frequency', 'choice', 'score'}
            and set(artifacts['conditioning.json']['placements']) == {'first', 'middle', 'last'}
            and artifacts['conditioning.json']['conditioning_contract'] == RECIPE['conditioning_contract']
            and result['pack']['augmentation_contract'] == RECIPE['augmentation_contract']
            and result['pack']['row_association_exact'] is True
            and all(artifacts['conditioning.json'][key] is True for key in (
                'row_attention_exact', 'neighbour_swap_exact', 'dense_reference_compared', 'position_ids_exact', 'auxiliary_excluded',
                'released_fp32_reference_verified', 'bf16_cache_rms_within_limit',
                'cache_state_invariant',
                'direct_state_response', 'auxiliary_state_response')),
            'Incomplete independent gradient or conditioning evidence')
    return result, sha(p)


def live_resources():
    with open('/proc/self/status') as proc:
        rss = next(int(line.split()[1]) * 1024 for line in proc if line.startswith('VmRSS:'))
    return dict(host_rss_bytes=rss, allocated_bytes=torch.cuda.memory_allocated(),
                reserved_bytes=torch.cuda.memory_reserved(), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


def observe_language_sdpa(batch):
    """Observe the first actual language call and query Torch's backend selector."""
    expected_batch, width = batch['input_ids'].shape
    observation = {}
    original = torch.nn.functional.scaled_dot_product_attention

    def sdpa(q, k, v, *args, **kwargs):
        if not observation and q.shape[0] == expected_batch and q.shape[-2] == width:
            mask = kwargs['attn_mask']
            causal = kwargs['is_causal']
            require(mask is None and causal is True and k.shape[-2] == width, 'H100 language prefill is not causal row SDPA')
            observation.update(query_shape=list(q.shape), key_shape=list(k.shape), mask_none=True, is_causal=True,
                               dtype=str(q.dtype), torch_backend_selection=None)
            selector = getattr(torch, '_fused_sdp_choice', None)
            if selector is not None:
                try:
                    choice = selector(q, k, v, **kwargs)
                    observation['torch_backend_selection'] = torch.nn.attention.SDPBackend(int(choice)).name
                except (TypeError, ValueError, RuntimeError) as exc:
                    observation['torch_backend_selector_error'] = str(exc)
        return original(q, k, v, *args, **kwargs)

    return patch.object(torch.nn.functional, 'scaled_dot_product_attention', sdpa), observation


def master_probes(optimizer):
    """Small deterministic samples of FP32 masters for each optimizer route."""
    return {g['group_name']: tuple(p.detach().flatten()[::max(1, p.numel() // 16)][:16].clone()
                                  for p in g['params']) for g in optimizer.param_groups}


def train(prep, root, approved_recipe, progress):
    entered = time.monotonic()
    require(os.environ.get('SLURM_JOB_ID', '').isdigit() and torch.cuda.device_count() == 1
            and 'H100' in torch.cuda.get_device_name(0), 'Use the single allocated H100')
    cpu, cpu_sha = cpu_gate(prep)
    binding = cpu['binding']
    require(approved_recipe == binding['identity']['recipe_raw_sha256'], 'Review and approve the exact recipe SHA')
    actual = environment() | {'python': sys.version}
    require(actual == cpu['framework'], 'H100 runtime differs from independent CPU gate')
    from data import NativeTrainingDataset, TrainingCollator, draw, loader, schedule_identity
    from objective import update
    from population import bind_audited_split
    from mibot.utils.doosan_native_conditioning import row_geometry

    observed = bind_audited_split(TRAIN, 'train', claix=True)
    require(observed == binding['population'], 'CPU-qualified population changed')
    require(root.resolve().parent == (HPC / 'runs' / NAME).resolve(), 'Use a fresh native run directory')
    # The batch shell reserves the root and owns the STOP_REQUESTED marker.
    require(root.is_dir() and not (root / 'run.json').exists(), 'Run root is not freshly reserved')
    checkpoints = root / 'checkpoints'
    checkpoints.mkdir(exist_ok=False)
    write(root / 'run.json', dict(binding=binding, cpu_receipt_sha256=cpu_sha,
                                 job_id=os.environ['SLURM_JOB_ID']))
    from model import GROUPS
    inventory = read(HERE / 'inventory.json')
    masters = inventory['total_elements']
    muon = sum(inventory['rows'][name]['elements'] for name in inventory['group_order'][GROUPS[0]])
    estimated_bytes = 4 * (masters * 3 - muon)
    expected_files = RECIPE['steps'] // RECIPE['checkpoint_every'] + 1
    free_disk = shutil.disk_usage(checkpoints).free
    require(free_disk > int(estimated_bytes * expected_files * 1.05), 'Insufficient space for all native milestones')
    free_gpu, total_gpu = torch.cuda.mem_get_info()
    persistent_floor = BASE.stat().st_size + 2 * masters + estimated_bytes
    require(free_gpu > persistent_floor, 'Insufficient H100 memory even for persistent tensors and gradients')
    print(f'NATIVE_RESOURCES free_device_bytes={free_gpu} total_device_bytes={total_gpu} '
          f'free_disk_bytes={free_disk} checkpoint_tensor_bytes={estimated_bytes}', flush=True)
    seed()
    ds = NativeTrainingDataset(TRAIN, observed)
    require(schedule_identity(ds) == binding['schedule_sha256']
            and [draw(ds, i) for i in range(RECIPE['batch'])] == cpu['pack']['draws'],
            'CPU-qualified uniform sample stream changed')
    torch.cuda.reset_peak_memory_stats()
    wrapper = build(BASE, 'cuda', verify_hash=False).train()
    opt = configure_optimizer(wrapper)
    sched = configure_scheduler(opt)
    check_optimizer(opt.state_dict(), 0)
    batches = loader(ds, TrainingCollator(), batch_bytes=cpu['pack']['bytes'])
    ledger = []
    step = 0
    started = time.monotonic()
    checkpoint_seconds = 0.
    last_progress = (0, started, checkpoint_seconds)
    slurm_end = float(os.environ['XR1_SLURM_END_EPOCH'])
    cutoff_epoch = slurm_end - RECIPE['slurm_stop_notice_seconds']
    cutoff = min(entered + RECIPE['stop_after_seconds'], time.monotonic() + cutoff_epoch - time.time())
    reason = 'target_reached'
    step_times = []
    device = torch.cuda.get_device_properties(0)
    gpu = dict(name=device.name, uuid=str(getattr(device, 'uuid', 'unknown')),
               compute_capability=[device.major, device.minor], device_memory_bytes=device.total_memory)
    components = receipt(prep / 'weighted_gradients.json')
    print('NATIVE_H100_ENVIRONMENT ' + json.dumps(dict(gpu=gpu, cpu_weighted_component_gradients=components),
                                                  sort_keys=True), flush=True)
    previous_probe_end = started
    health_rows = []
    attention = {}

    def persist(tag, step):
        nonlocal checkpoint_seconds
        began = time.monotonic()
        path = checkpoints / f'{tag}.ckpt'
        checksum = save(path, payload(wrapper, opt, sched, binding, step))
        row = dict(step=step, sha256=checksum, file=f'checkpoints/{path.name}')
        write_receipt(checkpoints / f'{tag}.json', row)
        cost = time.monotonic() - began
        checkpoint_seconds += cost
        print(f'NATIVE_CHECKPOINT {tag} {checksum} seconds={cost:.3f}', flush=True)
        return row

    print(f'NATIVE_START job={os.environ["SLURM_JOB_ID"]} batch=24 target={RECIPE["steps"]} '
          f'live_cutoff_epoch={cutoff_epoch} startup_seconds={started - entered:.3f}',
          flush=True)
    for batch in batches:
        if (root / 'STOP_REQUESTED').exists() or time.monotonic() >= cutoff:
            reason = 'allocation_cutoff'
            break
        require(batch['action'].shape == (24, 30, 60), 'B24 packing changed')
        lr_used = {g['group_name']: g['lr'] for g in opt.param_groups}
        gate = step < 64
        if gate:
            geometry = row_geometry(batch)
            progress.update(attempted_step=step + 1, row_geometry=geometry)
            masters_before = master_probes(opt)
        if step == 0:
            observer, attention = observe_language_sdpa(batch)
            progress['first_language_sdpa'] = attention
            with observer:
                losses = update(wrapper, opt, sched, batch, 'cuda', gate=True)
        else:
            losses = update(wrapper, opt, sched, batch, 'cuda', gate=gate)
        step += 1
        progress['completed_step'] = step
        if gate:
            require(bool(attention), 'First update did not expose a language SDPA call')
            check_optimizer(opt.state_dict(), step, check_finite=True)
            require(finite(p for p in wrapper.parameters() if p.requires_grad), 'Nonfinite FP32 master')
            after = master_probes(opt)
            changed = {key: int(torch.stack([(actual != original).any() for actual, original in
                                             zip(tensors, masters_before[key], strict=True)]).count_nonzero())
                       for key, tensors in after.items()}
            torch.cuda.synchronize()
            now = time.monotonic()
            interval = now - previous_probe_end
            previous_probe_end = now
            if step > 8:
                step_times.append(interval)
            mean_rate = 1 / statistics.mean(step_times) if step_times else None
            median_rate = 1 / statistics.median(step_times) if step_times else None
            remaining = max(0., cutoff - now)
            projected_step = min(RECIPE['steps'], step + int(remaining * mean_rate)) if mean_rate else None
            info = dict(step=step, elapsed_seconds=now - started, wall_step_seconds=interval,
                        lr_used=lr_used, losses=losses, changed_trainable_tensor_probes=changed,
                        grad_clip_limit=RECIPE['clip_grad_norm'], rows=geometry,
                        mean_updates_per_second_after_8=mean_rate, median_updates_per_second_after_8=median_rate,
                        projected_achievable_step_before_cutoff_excluding_future_checkpoint_io=projected_step,
                        clean_cutoff_seconds_remaining=remaining, **live_resources())
            health_rows.append(info)
            print('NATIVE_FIRST64 ' + json.dumps(info, sort_keys=True), flush=True)
            if step == 64:
                require(all(any(row['changed_trainable_tensor_probes'][group] for row in health_rows)
                            for group in changed), 'FP32 master probes did not change in every optimizer route')
                write_receipt(root / 'first64.json', dict(passed=True, gpu=gpu, language_sdpa=attention,
                              cpu_weighted_component_gradients=components, summary=info, updates=health_rows))
        if step % RECIPE['checkpoint_every'] == 0:
            ledger.append(persist(f'native-{step:06d}', step))
            progress['latest_numbered_checkpoint'] = ledger[-1]
        if step in (1, 64) or step % 100 == 0:
            torch.cuda.synchronize()
            now = time.monotonic()
            elapsed = now - started
            previous_step, previous_time, previous_io = last_progress
            interval = max(1e-6, now - previous_time - (checkpoint_seconds - previous_io))
            rate = (step - previous_step) / interval
            last_progress = (step, now, checkpoint_seconds)
            left = max(0.0, cutoff - now)
            projected = (RECIPE['steps'] - step) / (step / max(1e-6, elapsed - checkpoint_seconds))
            remaining_checkpoints = RECIPE['steps'] // RECIPE['checkpoint_every'] - len(ledger)
            projected_io = remaining_checkpoints * checkpoint_seconds / len(ledger) if ledger else None
            free, total = torch.cuda.mem_get_info()
            info = dict(step=step, losses=losses, interval_updates_s=rate, wall_updates_s=step / elapsed,
                        lr_used=lr_used, lr_next={g['group_name']: g['lr'] for g in opt.param_groups},
                        clean_cutoff_seconds_remaining=left, checkpoint_seconds=checkpoint_seconds,
                        projected_update_seconds=projected, projected_checkpoint_seconds=projected_io,
                        projected_updates_only_fit=projected <= left,
                        projected_fit_with_checkpoints=(None if projected_io is None else projected + projected_io <= left),
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        device_free_bytes=free, device_total_bytes=total)
            print('NATIVE_PROGRESS ' + json.dumps(info, sort_keys=True), flush=True)
    require(step > 0, 'Allocation stopped before the first completed update')
    require(step == RECIPE['steps'] or reason == 'allocation_cutoff', 'Sample stream ended early')
    # An on-milestone end points to exactly the same durable checkpoint.
    final = ledger[-1] if ledger and ledger[-1]['step'] == step else persist(f'native-{step:06d}-final', step)
    require([row['step'] for row in ledger] == list(range(RECIPE['checkpoint_every'], step + 1,
                                                       RECIPE['checkpoint_every'])), 'Milestone coverage differs')
    write_receipt(root / 'final_receipt.json', dict(schema='xr1-native-motion6-final-v1', binding=binding,
                  cpu_receipt_sha256=cpu_sha, completed_step=step, target=RECIPE['steps'],
                  first64_passed=step >= 64, reason=reason, final=final, milestones=ledger))
    print(f'NATIVE_FINAL completed={step} target={RECIPE["steps"]} reason={reason}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('preparation', type=Path)
    p.add_argument('run', type=Path)
    p.add_argument('approved_recipe')
    a = p.parse_args()
    progress = {'completed_step': 0}
    try:
        train(a.preparation, a.run, a.approved_recipe, progress)
    except Exception:
        if a.run.is_dir() and a.run.resolve().parent == (HPC / 'runs' / NAME).resolve():
            if torch.cuda.is_initialized():
                progress.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                peak_reserved_bytes=torch.cuda.max_memory_reserved())
            write_receipt(a.run / 'failure.json', dict(**progress, job_id=os.getenv('SLURM_JOB_ID'),
                                                      traceback=traceback.format_exc()))
        raise
