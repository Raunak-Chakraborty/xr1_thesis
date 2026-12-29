"""VAL476 inference on two physical A5000s, with paired archived predictions."""
import argparse
import copy
import fcntl
import gc
import hashlib
import importlib.util
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np

from contract import HERE, PROCESSOR, RECIPE, processor_identity, read, receipt, require, sha, verify, write_receipt
from operations import exported

KIT = 'xr1/experiments/tcp_muon_expanded_trajectory_48k_v1'
SSD = Path('/mnt/robotics_ssd/ktt_rc_robotics_thesis')
VAL = Path.home() / 'robotics_thesis/xr1_lab/datasets/doosan_xr1_force_free_language_v2/splits/val'
WORK = SSD / 'xr1_inference_workspace_v1/restore_inputs'
PROCESSOR_DIR = WORK / 'processor/processor/Qwen3-VL-4B-Instruct'
BASE = SSD / 'xr1_inference_assets/xr1_two_successful_inference_v1/shared/pretrained/model_states.pt'
ARRAYS = SSD / 'xr1_offline_evaluation/job6271818_v1/reference476.npz'
ARRAYS_SHA = '7b91ae673eeae041069a30086c02e18642c60715b0ea2764e93d12639cdc1381'
CHECK_WINDOWS = tuple(np.linspace(0, 475, 6, dtype=int).tolist())
PREFIXES = (3, 5, 8, 15, 30)


def task_of(episode):
    return '/'.join(Path(episode).parts[:3])


def archived(source):
    for line in (HERE / 'evaluator_reference.sha256').read_text().splitlines():
        checksum, name = line.split('  ', 1)
        verify(source / name, checksum)
    location = source / KIT / 'reference/evaluator'
    selection = read(location / 'selection476.json')
    require(selection['split'] == 'val' and selection['action_horizon'] == 30
            and len(selection['windows']) == 476, 'Archived selection schema differs')
    refs = read(location / 'muon48_metrics.json')
    require(len(refs) == 476, 'Archived window metrics differ')
    for w, ref in zip(selection['windows'], refs, strict=True):
        require((w['sample_index'], w['frame_index'], w['episode_relative'], w['seed'], w['suite'])
                == (ref['sample_index'], ref['frame_index'], ref['episode'], ref['seed'], ref['suite']),
                'Archived paired seeds or windows differ')
    from population import records
    require(read(location / 'local_preflight.json')['validation_json_sha256']
            == {name: row['source_sha256'] for name, row in records('val').items()},
            'D03 and archived validation episode bytes differ')
    path = source / 'xr1/mibot/utils/tcp_continuation_device.py'
    module = importlib.util.module_from_spec(importlib.util.spec_from_file_location('archive_gpu_guard', path))
    module.__spec__.loader.exec_module(module)
    return selection['windows'], refs, module.gpu_guard_shared


def preflight(source, transfer, *, verify_files):
    from population import bind_audited_split

    windows, refs, guard = archived(source)
    index = exported(transfer, verify_files=verify_files)
    require(SSD.parent.is_mount() and Path(os.environ['HF_HOME']).resolve()
            == (SSD / 'xr1_inference_workspace_v1/hf_cache').resolve(), 'Workstation assets differ')
    require(importlib.util.find_spec('decord') is not None, 'Workstation video decoder is unavailable')
    processor_identity()
    for name in PROCESSOR.keys() - {'config.json'}:
        verify(PROCESSOR_DIR / name, PROCESSOR[name])
    if verify_files:
        verify(BASE, RECIPE['base_sha256'])
        verify(ARRAYS, ARRAYS_SHA)
        bind_audited_split(VAL, 'val')
    return index, windows, refs, guard


class Inputs:
    def __init__(self):
        from transformers import AutoProcessor
        from mibot.data.collate import custom_collate
        from mibot.data.datasets.doosan_json_dataset import DoosanValidationDataset
        from contract import stats

        self.stats = stats()
        # The legacy adapter is used only for the historical index and observation images.
        cfg = {key: self.stats[key] for key in ('mean', 'std', 'q01', 'q99')}
        cfg.update(paths=[str(VAL)], batch_size=1, use_wrench=False)
        self.dataset = DoosanValidationDataset(dict(train_datasets=cfg, max_steps=1))
        require(len(self.dataset) == 34652, 'Archived VAL frame index differs')

        class LocalProcessor:
            @staticmethod
            def from_pretrained(identifier, *args, **kwargs):
                require(identifier == 'Qwen/Qwen3-VL-4B-Instruct', 'Wrong processor')
                return AutoProcessor.from_pretrained(str(PROCESSOR_DIR), *args, local_files_only=True, **kwargs)

        prior = custom_collate.AutoProcessor
        try:
            custom_collate.AutoProcessor = LocalProcessor
            self.collator = custom_collate.CustomCollate(strict_samples=True, expected_views=2)
        finally:
            custom_collate.AutoProcessor = prior

    def window(self, w, ref):
        import torch
        from inference import Observation, pack
        from inference import measured_increments
        from mibot.utils import doosan_native_tcp as nt

        index, frame = w['sample_index'], w['frame_index']
        sample = self.dataset.samples[index]
        require(Path(sample['file']).relative_to(VAL).as_posix() == w['episode_relative']
                and sample['frame_index'] == frame, 'Legacy validation index mapping drift')
        episode = self.dataset._read_json(sample['file'])
        n = nt.steps_at(episode, frame)
        if not n:
            return None
        random.seed(w['prompt_seed'])
        messages = self.dataset[index]['messages'][:2]
        legacy = self.collator.processor.apply_chat_template(
            [messages], tokenize=True, return_dict=True, return_tensors='pt', padding=True,
            images_kwargs={'do_resize': False})
        for key, label in [('input_ids', 'token'), ('pixel_values', 'pixel')]:
            require(hashlib.sha256(legacy[key].numpy().tobytes()).hexdigest() == ref[f'input_{label}_sha256'],
                    f'Historical observation {label} differs at window {index}')
        observation = Observation.from_episode(episode, frame)
        batch = pack(self.collator, messages, observation, self.stats)
        require(torch.equal(batch['pixel_values'], legacy['pixel_values'])
                and torch.equal(batch['input_ids'], legacy['input_ids']),
                'Native observation changed historical images or instruction tokens')
        legacy_target = np.asarray(episode['actions']['semantic'][frame:frame + n], np.float64)[:, :6]
        return observation, batch, measured_increments(episode, frame, n), messages, legacy_target


def perturb(messages, camera, mode):
    from PIL import Image, ImageChops

    changed = copy.deepcopy(messages)
    views = [entry for entry in changed[0]['content'] if entry['type'] == 'image']
    require(len(views) == 2, 'Expected exactly two original camera images')
    image = views[camera]['image']
    black = Image.new('RGB', image.size)
    if mode == 'black':
        views[camera]['image'] = black
    else:
        dx = 8 if mode == 'right8' else -8
        shifted = ImageChops.offset(image, dx, 0)
        box = (0, 0, dx, image.height) if dx > 0 else (image.width + dx, 0, image.width, image.height)
        shifted.paste(black.crop(box), box)
        views[camera]['image'] = shifted
    return changed


def predict(model, window, batch):
    import torch
    from data import to_device

    generator = torch.Generator(device='cuda').manual_seed(window['seed'])
    noise = torch.randn(batch['action'].shape, dtype=torch.bfloat16, device='cuda', generator=generator)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        out = model.generate(to_device(batch, 'cuda'), inference_noise=noise)
    require(out.shape == (1, 30, 60) and torch.isfinite(out[..., :6]).all()
            and not out[..., 6:].count_nonzero(), 'Native solver output differs')
    return out[0].float().cpu().numpy()


def infer_one(source, transfer, out, gpu, window_index, step):
    """Decode one archived observation with a verified native checkpoint."""
    import torch
    from inference import decode, load_offline, physical_metrics
    from population import records

    index, windows, refs, guard = preflight(source, transfer, verify_files=False)
    require(out is not None and not out.exists() and gpu is not None
            and 0 <= window_index < len(windows), 'Choose a new output, physical GPU and valid VAL476 index')
    guard(gpu, worker=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    w, ref = windows[window_index], refs[window_index]
    verify(VAL / w['episode_relative'], records('val')[w['episode_relative']]['source_sha256'])
    entries = index['checkpoints']
    if step is not None:
        entries = [row for row in entries if row['step'] == step]
    require(entries, 'Requested step is absent from the verified export')
    row = entries[-1]
    inputs = Inputs()
    item = inputs.window(w, ref)
    require(item is not None, 'Selected observation has no eligible future prefix')
    obs, batch, target, _, _ = item
    model = load_offline(BASE, transfer / row['file'], index['binding'], row['step'], row['sha256'], 'cuda').model
    motion = decode(predict(model, w, batch), obs, inputs.stats)
    prefix = np.column_stack(tuple(motion.values()))[:len(target)]
    write_receipt(out, dict(checkpoint=row, window_index=window_index, episode=w['episode_relative'],
                           frame_index=w['frame_index'], seed=w['seed'], metrics=physical_metrics(prefix, target),
                           valid_horizon=len(target), **{key: x.tolist() for key, x in motion.items()}))


def metrics_summary(rows, field):
    valid = [row[field] for row in rows if row['valid_horizon']]
    require(valid, 'No common valid evaluation windows')
    return {key: dict(mean=float(np.mean([r[key] for r in valid])),
                      median=float(np.median([r[key] for r in valid])),
                      p90=float(np.quantile([r[key] for r in valid], .9))) for key in valid[0]}


def episode_metric(rows, measure):
    by_episode = {}
    for row in rows:
        value = measure(row)
        if value is not None:
            by_episode.setdefault(row['episode_relative'], []).append(float(value))
    if not by_episode:
        return dict(windows=0, episodes=0, episode_mean=None, episode_bootstrap_95=None)
    means = np.array([np.mean(values) for _, values in sorted(by_episode.items())])
    interval = None
    if len(means) > 1:
        rng = np.random.default_rng(476)
        trials = means[rng.integers(len(means), size=(2000, len(means)))].mean(axis=1)
        interval = np.quantile(trials, [.025, .975]).tolist()
    return dict(windows=sum(map(len, by_episode.values())), episodes=len(means), episode_mean=float(means.mean()),
                episode_bootstrap_95=interval)


def coverage_summary(results):
    from population import records

    all_tasks = {}
    for episode in records('val'):
        all_tasks.setdefault(task_of(episode), set()).add(episode)
    groups = {'all': results} | {task: [r for r in results if r['task'] == task] for task in sorted(all_tasks)}
    grouped = {}
    for task, rows in groups.items():
        scored = [r for r in rows if r['valid_horizon']]
        events = [r for r in scored if r['events']['onset'] is not None]
        reversals = [r for r in scored if r['events']['reversals']]
        visual = [r for r in scored if r.get('sensitivity')]
        grouped[task] = dict(available_episodes=len(records('val')) if task == 'all' else len(all_tasks[task]),
                             selected_windows=len(rows), scored_windows=len(scored),
                             selected_episodes=len({r['episode_relative'] for r in rows}),
                             scored_episodes=len({r['episode_relative'] for r in scored}),
                             visual_windows=len(visual), visual_episodes=len({r['episode_relative'] for r in visual}),
                             onset_detected=episode_metric(events, lambda r: r['events']['onset']['predicted_step'] is not None),
                             onset_delay_steps=episode_metric(events, lambda r: r['events']['onset']['delay_steps']),
                             reversal_count=sum(len(r['events']['reversals']) for r in reversals),
                             reversal_match=episode_metric(reversals, lambda r: np.mean(
                                 [event['matched'] for event in r['events']['reversals']])),
                             quiet_drift_mm=episode_metric(scored, lambda r: (r['events']['quiet_drift'] or {}).get('translation_mm')),
                             quiet_drift_deg=episode_metric(scored, lambda r: (r['events']['quiet_drift'] or {}).get('rotation_deg')))
        prefix_summary = {}
        for horizon in map(str, PREFIXES):
            common = [r for r in scored if horizon in r['fixed_horizons']]
            metrics = {}
            for key in ('endpoint_translation_mm', 'endpoint_rotation_deg'):
                metrics[key] = episode_metric(common, lambda r: r['fixed_horizons'][horizon]['native'][key])
                metrics['paired_native_minus_muon48_' + key] = episode_metric(
                    common, lambda r: r['fixed_horizons'][horizon]['native'][key]
                    - r['fixed_horizons'][horizon]['muon48'][key])
            for key in ('lateral_projection_mm', 'lateral_cosine', 'lateral_endpoint_error_mm',
                        'rotation_projection_deg', 'rotation_cosine'):
                metrics[key] = episode_metric(common, lambda r: r['fixed_horizons'][horizon]['direction'][key])
            prefix_summary[horizon] = dict(windows=len(common), episodes=len({r['episode_relative'] for r in common}),
                                           **metrics)
        grouped[task]['horizons'] = prefix_summary
        grouped[task]['paired_visual_projection_mm'] = {
            key: episode_metric(visual, lambda r: r['sensitivity'][key]['residual_projection_mm'])
            for key in (visual[0]['sensitivity'] if visual else {})
        }
    return grouped


def worker(source, transfer, out, gpu):
    import torch
    from inference import correction_metrics, decode, load_offline, motion_events, pack, physical_metrics, sensitivity_metrics

    index, windows, refs, guard = preflight(source, transfer, verify_files=False)
    plan = receipt(out / 'plan.json')
    uid = guard(gpu, worker=True)
    require(uid == plan['gpus'][str(gpu)] and sha(transfer / 'candidates.json') == plan['transfer_sha256'],
            'Physical GPU or transfer changed')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    inputs = Inputs()
    candidates = index['checkpoints']
    first_task_windows = {}
    for i, window in enumerate(windows):
        first_task_windows.setdefault(task_of(window['episode_relative']), i)
    visual_windows = set(CHECK_WINDOWS) | set(first_task_windows.values())
    parity_inputs = [(i, inputs.window(windows[i], refs[i])) for i in CHECK_WINDOWS]
    parity_inputs = [(i, item) for i, item in parity_inputs if item is not None]
    require(parity_inputs, 'No valid parity windows')
    wrapper = None

    def activate(row):
        nonlocal wrapper
        guard(gpu, worker=True, min_free=0)
        path = transfer / row['file']
        wrapper = load_offline(BASE, path, index['binding'], row['step'], row['sha256'], 'cuda',
                               wrapper=wrapper, verify_base=False)
        return wrapper.model

    def parity_prediction(row):
        model = activate(row)
        return [predict(model, windows[i], item[1]) for i, item in parity_inputs]

    def base_motion(model, w, batch, obs):
        result = decode(predict(model, w, batch), obs, inputs.stats)
        return np.concatenate((result['delta_tcp_pos'], result['delta_tcp_rotvec']), axis=-1)

    a, b = candidates[0], candidates[-1]
    cold_a = parity_prediction(a)
    wrapper = None
    gc.collect()
    torch.cuda.empty_cache()
    cold_b = parity_prediction(b)
    for row, expected in ((a, cold_a), (b, cold_b), (a, cold_a)):
        require(all(np.array_equal(x, y) for x, y in zip(parity_prediction(row), expected, strict=True)),
                f'Cold/persistent prediction differs on physical GPU {gpu}')
    parity = dict(uuid=uid, a=a['sha256'], b=b['sha256'], exact=True,
                  indices=[i for i, _ in parity_inputs], distinct=a != b)
    print(f'NATIVE_EVAL GPU {gpu} parity PASS', flush=True)
    with np.load(ARRAYS, allow_pickle=False) as archive:
        historical = archive['muon48_prediction_physical']
        truth = archive['muon48_target_physical']
        mask = archive['muon48_action_mask'].astype(bool)
    require(historical.shape == truth.shape == mask.shape and historical.shape[:2] == (476, 30),
            'Historical prediction arrays differ')
    for row in candidates[gpu::2]:
        tag = f"step-{row['step']:06d}"
        output = out / f'{tag}.json'
        if output.exists():
            old = receipt(output)
            require(old['entry'] == row and old['parity'] == parity and old['plan'] == plan,
                    f'Existing result differs: {tag}')
            continue
        model = activate(row)
        results = []
        print(f'NATIVE_EVAL GPU {gpu} {tag} 0/476', flush=True)
        for i, w in enumerate(windows):
            item = inputs.window(w, refs[i])
            row_info = {key: w[key] for key in ('sample_index', 'frame_index', 'episode_relative', 'seed', 'suite')}
            row_info['task'] = task_of(w['episode_relative'])
            h = 0
            if item is not None:
                obs, batch, target, messages, legacy_target = item
                old_valid = mask[i, :, :6].all(axis=1)
                missing = np.flatnonzero(~old_valid)
                h = min(len(target), int(missing[0]) if len(missing) else 30)
                if h:
                    target = target[:h]
                    np.testing.assert_allclose(legacy_target[:h], truth[i, :h, :6], rtol=0, atol=1e-8)
                    clean = base_motion(model, w, batch, obs)[:h]
                    row_info.update(native=physical_metrics(clean, target),
                                    muon48=physical_metrics(historical[i, :h, :6], target),
                                    events=motion_events(clean, target, obs),
                                    fixed_horizons={
                                        str(k): dict(native=physical_metrics(clean[:k], target[:k]),
                                                     muon48=physical_metrics(historical[i, :k, :6], target[:k]),
                                                     direction=correction_metrics(clean[:k], target[:k], obs))
                                        for k in PREFIXES if k <= h
                                    })
                    if i in visual_windows:
                        row_info['sensitivity'] = {}
                        for camera in range(2):
                            for mode in ('black', 'right8', 'left8'):
                                changed = pack(inputs.collator, perturb(messages, camera, mode), obs, inputs.stats)
                                delta = base_motion(model, w, changed, obs)[:h]
                                row_info['sensitivity'][f'camera{camera}_{mode}'] = sensitivity_metrics(clean, delta, target)
            results.append(row_info | {'valid_horizon': h})
            if (i + 1) % 25 == 0 or i + 1 == 476:
                print(f'NATIVE_EVAL GPU {gpu} {tag} {i + 1}/476', flush=True)
        fixed = {}
        for h in map(str, PREFIXES):
            common = [r['fixed_horizons'][h] | {'valid_horizon': int(h)} for r in results
                      if h in r.get('fixed_horizons', {})]
            if common:
                fixed[h] = dict(windows=len(common), native=metrics_summary(common, 'native'),
                                muon48=metrics_summary(common, 'muon48'))
        write_receipt(output, dict(plan=plan, entry=row, parity=parity, windows=results,
                      scored=sum(bool(r['valid_horizon']) for r in results),
                      native=metrics_summary(results, 'native'), muon48=metrics_summary(results, 'muon48'),
                      fixed_horizons=fixed, task_coverage=coverage_summary(results),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved()))


def run(source, transfer, out):
    index, _, _, guard = preflight(source, transfer, verify_files=True)
    out.mkdir(exist_ok=True)
    with (out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ids = {str(i): guard(i) for i in range(2)}
        require(len(set(ids.values())) == 2, 'Expected two distinct physical A5000s')
        plan = dict(schema='xr1-native-motion6-val476-measured-v2', conditioning=RECIPE['conditioning_contract'],
                    transfer_sha256=sha(transfer / 'candidates.json'), gpus=ids,
                    reference_manifest_sha256=sha(HERE / 'evaluator_reference.sha256'))
        path = out / 'plan.json'
        if path.exists():
            require(receipt(path) == plan, 'Existing result plan differs')
        else:
            write_receipt(path, plan)
        procs = []
        try:
            for i in range(2):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=ids[str(i)])
                procs.append(subprocess.Popen([sys.executable, '-u', '-B', __file__, 'worker',
                                               str(source), str(transfer), str(out), '--gpu', str(i)], env=env))
            require([p.wait() for p in procs] == [0, 0], 'A workstation worker failed')
        finally:
            for p in procs:
                if p.poll() is None:
                    p.terminate()
                    p.wait()
        summary = []
        for row in index['checkpoints']:
            path = out / f"step-{row['step']:06d}.json"
            result = receipt(path)
            require(result['entry'] == row and result['plan'] == plan and result['parity']['exact'],
                    'Candidate receipt differs')
            summary.append({k: result[k] for k in ('entry', 'scored', 'native', 'muon48', 'fixed_horizons',
                                                  'task_coverage')} | {'sha256': sha(path)})
        steps = [row['entry']['step'] for row in summary]
        lifecycle = dict(early=steps[0], middle=min(steps, key=lambda x: abs(x - steps[-1] / 2)), late=steps[-1])
        result = dict(schema=plan['schema'], candidates=summary, plan=plan, lifecycle_steps=lifecycle,
                      historical_checkpoint_reruns=0, sealed_test_opened=False)
        path = out / 'evaluation_receipt.json'
        if path.exists():
            require(receipt(path) == result, 'Existing final evaluation receipt differs')
        else:
            write_receipt(path, result)
        print(f'NATIVE_EVAL PASS candidates={len(summary)} receipt={path}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=('preflight', 'infer', 'run', 'worker'))
    p.add_argument('source', type=Path)
    p.add_argument('transfer', type=Path)
    p.add_argument('out', type=Path, nargs='?')
    p.add_argument('--gpu', type=int, choices=(0, 1))
    p.add_argument('--window', type=int, default=0)
    p.add_argument('--step', type=int)
    a = p.parse_args()
    require(not os.getenv('XR1_DOOSAN_ZIP_CACHE_ROOT') and not os.getenv('XR1_DOOSAN_OFFLINE_FRAME_ROOT'),
            'Use the archived workstation observation path')
    if a.command == 'preflight':
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Run standalone preflight with CUDA hidden')
        index, *_ = preflight(a.source, a.transfer, verify_files=True)
        print(f'NATIVE_VAL476_PREFLIGHT=PASS candidates={len(index["checkpoints"])}')
    elif a.command == 'worker':
        worker(a.source, a.transfer, a.out, a.gpu)
    elif a.command == 'infer':
        infer_one(a.source, a.transfer, a.out, a.gpu, a.window, a.step)
    else:
        run(a.source, a.transfer, a.out)
