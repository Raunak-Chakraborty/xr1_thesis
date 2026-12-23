"""Offline-only VAL476 runner using the archived observation and metric code."""
import argparse
import csv
import fcntl
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from contract import BASE_SHA, HERE, REPO, config, read, require, sha, verify_bytes, write
from operations import exported

LEGACY_KIT = 'xr1/experiments/tcp_muon_expanded_trajectory_48k_v1'
SSD = Path('/mnt/robotics_ssd/ktt_rc_robotics_thesis')


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def references(source):
    for line in (HERE / 'evaluator_reference.sha256').read_text().splitlines():
        checksum, name = line.split('  ', 1)
        verify_bytes(source / name, checksum)
    import mibot.utils
    kit = source / LEGACY_KIT
    # Only import the reviewed evaluator helpers from the archived source.
    load_module('mibot.utils.tcp_expanded_contract', source / 'xr1/mibot/utils/tcp_expanded_contract.py')
    gpu = load_module('xr1_last2_archived_gpu', source / 'xr1/mibot/utils/tcp_continuation_device.py')
    saved = sys.path[:]
    try:
        evaluator = load_module('xr1_last2_archived_evaluator', kit / 'evaluate_tcp_expanded.py')
    finally:
        sys.path[:] = saved
    return evaluator, gpu.gpu_guard_shared


def preflight(source, transfer, *, verify_transfer=True):
    require(not verify_transfer or os.environ.get('CUDA_VISIBLE_DEVICES') == '',
            'Use CUDA-hidden environment for the standalone preflight')
    require(SSD.parent.is_mount(), 'Offline evaluation SSD is not mounted')
    ref, gpu_guard = references(source)
    index = exported(transfer, verify_files=verify_transfer)
    from transformers.utils.hub import cached_file
    require(Path(os.environ['HF_HOME']).resolve() == ref.HF.resolve(), 'Unexpected Qwen cache')
    hf_config = Path(cached_file('Qwen/Qwen3-VL-4B-Instruct', 'config.json', local_files_only=True))
    require(hf_config.resolve().is_relative_to(ref.HF.resolve()), 'Model config escaped Qwen cache')
    verify_bytes(hf_config, 'edac7703329133edfc53e46ac0081835144c99d7eebf28b71c732694d435224d')
    require(ref.REF_PROCESSOR.is_dir() and ref.VAL.is_dir(), 'Missing original local processor or VAL split')
    pre = read(ref.HERE / 'reference/evaluator/local_preflight.json')
    if verify_transfer:
        verify_bytes(ref.reference.BASE, BASE_SHA)
        verify_bytes(ref.REFERENCE_ARRAYS, ref.ARRAYS_SHA)
        require({p.relative_to(ref.VAL).as_posix() for p in ref.VAL.rglob('*.json')}
                == set(pre['validation_json_sha256']), 'VAL split JSON inventory changed')
        for file, value in pre['validation_json_sha256'].items():
            verify_bytes(ref.VAL / file, value)
    ref.reference.norm(config()['data']['params']['train_datasets'])
    from mibot.models.VLA.XR1 import xr1
    require(Path(sys.modules[xr1.__module__].__file__).resolve().is_relative_to(REPO / 'xr1/mibot'),
            'Historical evaluator shadowed the training model namespace')
    return index, ref, gpu_guard


class Persistent:
    def __init__(self, base):
        self.base = base
        self.wrapper = None

    def reset(self):
        import gc
        import torch
        self.wrapper = None
        gc.collect()
        torch.cuda.empty_cache()

    def restore(self, transfer, row, inputs):
        import torch
        from checkpoint import check_checkpoint
        from inventory import check_model
        from mibot.models.VLA.XR1 import xr1
        from mibot.models.runner.doosan_fresh_runner import install_motion_partial_state
        from mibot.utils.doosan_last_n import apply_last_n_policy

        path = transfer / row['file']
        verify_bytes(path, row['sha256'])
        ck = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
        require(check_checkpoint(ck, inputs, inspect_optimizer=False) == row['step'],
                'Candidate is not the bound Last2 milestone')
        if self.wrapper is None:
            cfg = dict(config()['model']['params']['model'])
            require(cfg.pop('type') == 'xr1', 'Wrong evaluation architecture')
            wrapper = torch.nn.Module()
            wrapper.model = xr1(**cfg)
            released = torch.load(self.base, map_location='cpu', mmap=True, weights_only=True)
            wrapper.load_state_dict(released['module'], strict=True)
            del released
            report = apply_last_n_policy(wrapper.model, 2)
            selected = ['model.' + name for name in report['trainable_names']]
            with torch.no_grad():
                for p in wrapper.parameters():
                    if p.requires_grad:
                        p.data = p.detach().float().contiguous()
            check_model(wrapper)
            install_motion_partial_state(wrapper, selected)
            require(wrapper.model.num_steps == 5 and wrapper.model.action_shape == (30, 60),
                    'Original inference horizon or flow solver changed')
            self.wrapper = wrapper.eval().to('cuda:0')
        self.wrapper.load_state_dict(ck['state_dict'])
        # Compare actual GPU masters after copying, including earlier block keys.
        for name, value in self.wrapper.state_dict().items():
            require(value.dtype == torch.float32 and torch.equal(value.cpu(), ck['state_dict'][name]),
                    f'Persistent Last2 FP32 restore differs: {name}')
        return self.wrapper.model


def valid_candidate(out, row, parity):
    if not (out / 'audit.json').is_file():
        return False
    audit = read(out / 'audit.json')
    require(audit['entry'] == row and audit['parity'] == parity and audit['windows'] == 476,
            f'Existing result does not match the candidate: {out}')
    for file, value in audit['artifacts'].items():
        verify_bytes(out / file, value)
    return True


def legacy_scores(prediction, normalized_target, physical, target, mask):
    # Same per-window calculations as the archived expanded TCP evaluator.
    delta = physical[mask[:, 0], :7] - target[mask[:, 0], :7]
    moving = mask[:, 0]
    return dict(first5_normalized_motion_mae=float(np.abs(prediction[:5, :6] - normalized_target[:5, :6]).mean()),
                first5_translation_error_mm=float(np.linalg.norm(delta[:5, :3], axis=1).mean() * 1000),
                first5_rotation_error_deg=float(np.linalg.norm(delta[:5, 3:6], axis=1).mean() * 180 / np.pi),
                net_translation_error_mm=float(np.linalg.norm(delta[:, :3].sum(0)) * 1000),
                false_open_action_count=int(np.sum((physical[moving, 6] >= .5) & (target[moving, 6] < .5))))


def worker(source, transfer, out, gpu):
    import torch

    index, ref, guard = preflight(source, transfer, verify_transfer=False)
    plan = read(out / 'plan.json')
    require(plan['transfer_sha256'] == sha(transfer / 'candidates.json'), 'Evaluation transfer changed')
    uuid = guard(gpu, worker=True)
    require(uuid == plan['gpus'][str(gpu)], 'Physical GPU binding drift')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    a, b = index['checkpoints'][0], index['checkpoints'][-1]
    parity = dict(uuid=uuid, a=a['sha256'], b=b['sha256'],
                  windows=np.linspace(0, 475, 6, dtype=int).tolist(), exact=True,
                  selection=ref.SELECTIONS['val476'][1])
    root = out / f'gpu-{gpu}'
    root.mkdir(exist_ok=True)
    assigned = index['checkpoints'][list(plan['order']).index(gpu)::2]
    pending = [row for row in assigned if not valid_candidate(root / f"step-{row['step']:06d}", row, parity)]
    if not pending:
        return
    chosen, mean, std = ref.prepare_windows('val476', config()['data']['params']['train_datasets'])
    from mibot.utils.io import denormalize_action
    model_slot = Persistent(ref.reference.BASE)

    def predict(row, indices):
        guard(gpu, worker=True, min_free=0)
        model = model_slot.restore(transfer, row, index['inputs'])
        return np.stack([ref.predict(model, chosen[i][0], chosen[i][1])[0] for i in indices])

    cold_a = predict(a, parity['windows'])
    model_slot.reset()
    cold_b = predict(b, parity['windows'])
    for row, expected in ((a, cold_a), (b, cold_b), (a, cold_a)):
        require(np.array_equal(predict(row, parity['windows']), expected),
                f'Cold/persistent A-B-A prediction drift on GPU {gpu}')
    write(root / f'parity-{time.time_ns()}.json', parity)
    for row in pending:
        tag = f"step-{row['step']:06d}"
        stage = root / f'.{tag}-{time.time_ns()}'
        stage.mkdir()
        print(f'GPU {gpu} evaluating {tag} on frozen VAL476', flush=True)
        predictions = predict(row, range(476))
        targets, masks, normalized_targets = (np.stack([item[i] for item in chosen]) for i in (4, 5, 6))
        physical = np.stack([denormalize_action(p, mean, std).astype(np.float64) for p in predictions])
        windows = [window[0] for window in chosen]
        ref.write_report(stage, tag, ref.calculate(tag, physical, targets, masks, windows))
        rows = [legacy_scores(*args) for args in
                zip(predictions, normalized_targets, physical, targets, masks, strict=True)]
        scores = {key: (sum(row[key] for row in rows) if key == 'false_open_action_count'
                        else float(np.mean([row[key] for row in rows]))) for key in rows[0]}
        write(stage / 'metrics.json', dict(summary=scores, windows=rows))
        np.savez_compressed(stage / 'predictions.npz', prediction_normalized=predictions,
                            prediction_physical=physical, target_physical=targets, action_mask=masks,
                            target_normalized=normalized_targets,
                            samples=[w['sample_index'] for w in windows], seeds=[w['seed'] for w in windows],
                            tokens=[x[2] for x in chosen], pixels=[x[3] for x in chosen])
        write(stage / 'audit.json', dict(entry=row, parity=parity, windows=476,
                                        artifacts={p.name: sha(p) for p in stage.iterdir()},
                                        peak_reserved=torch.cuda.max_memory_reserved()))
        require(not (root / tag).exists(), 'Candidate output already exists')
        stage.rename(root / tag)
        print(f'GPU {gpu} verified {tag}', flush=True)


def run(source, transfer, out, gpus):
    index, ref, guard = preflight(source, transfer, verify_transfer=False)
    exported(transfer, verify_files=True)
    verify_bytes(ref.reference.BASE, BASE_SHA)
    verify_bytes(ref.REFERENCE_ARRAYS, ref.ARRAYS_SHA)
    pre = read(ref.HERE / 'reference/evaluator/local_preflight.json')
    require({p.relative_to(ref.VAL).as_posix() for p in ref.VAL.rglob('*.json')}
            == set(pre['validation_json_sha256']), 'Validation split JSON inventory changed')
    for file, value in pre['validation_json_sha256'].items():
        verify_bytes(ref.VAL / file, value)
    require(gpus == [0, 1], 'Use both workstation RTX A5000 GPUs in physical order')
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        uuids = {str(gpu): guard(gpu) for gpu in gpus}
        require(len(set(uuids.values())) == 2, 'Duplicated physical GPU')
        plan = dict(transfer_sha256=sha(transfer / 'candidates.json'), order=gpus, gpus=uuids,
                    historical_evaluator_manifest_sha256=sha(HERE / 'evaluator_reference.sha256'))
        if (out / 'plan.json').exists():
            require(read(out / 'plan.json') == plan, 'Existing evaluation plan differs')
        else:
            write(out / 'plan.json', plan)
        children = []
        try:
            for gpu in gpus:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuids[str(gpu)], MAX_LENGTH='12288')
                children.append(subprocess.Popen([sys.executable, '-u', '-B', str(Path(__file__)),
                    'worker', str(source), str(transfer), str(out), '--gpu', str(gpu)], env=env))
            statuses = [proc.wait() for proc in children]
            require(statuses == [0, 0], f'Offline GPU workers failed: {statuses}')
        finally:
            for proc in children:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
        summary = []
        with (ref.HERE / 'reference/results/checkpoint_comparison.csv').open(newline='') as stream:
            summary.extend(dict(row, evidence='saved_historical_validation') for row in csv.DictReader(stream))
        for i, row in enumerate(index['checkpoints']):
            tag = f"step-{row['step']:06d}"
            directory = out / f'gpu-{gpus[i%2]}' / tag
            audit = read(directory / 'audit.json')
            require(valid_candidate(directory, row, audit['parity']) and audit['parity']['exact'],
                    'Failed final candidate audit')
            summary.append(dict(model=tag, step=row['step'], evidence='new_val476',
                                **read(directory / 'metrics.json')['summary'],
                                **ref.reference.extended(read(directory / f'{tag}_trajectory_summary.json'))))
        if not (out / 'evaluation_receipt.json').exists():
            with (out / 'comparison.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in summary for k in row)))
                writer.writeheader()
                writer.writerows(summary)
            write(out / 'evaluation_receipt.json', dict(candidates=len(index['checkpoints']),
                        predictions=476*len(index['checkpoints']), comparison_sha256=sha(out / 'comparison.csv'),
                        cold_persistent_parity='exact_A_B_A', training_source=index['inputs'],
                        historical_checkpoint_runs=0, sealed_test_opened=False, plan=plan))
        result = read(out / 'evaluation_receipt.json')
        verify_bytes(out / 'comparison.csv', result['comparison_sha256'])
        print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('preflight', 'run', 'worker'))
    parser.add_argument('reference_source', type=Path)
    parser.add_argument('transfer', type=Path)
    parser.add_argument('out', nargs='?', type=Path)
    parser.add_argument('--gpus', nargs=2, type=int, default=[0, 1])
    parser.add_argument('--gpu', type=int)
    args = parser.parse_args()
    require(os.environ.get('HF_HUB_OFFLINE') == '1' and os.environ.get('TRANSFORMERS_OFFLINE') == '1',
            'Offline evaluation requires the verified local caches')
    if args.command == 'preflight':
        index, _, _ = preflight(args.reference_source.resolve(), args.transfer)
        print(f"VAL476_PREFLIGHT=PASS candidates={len(index['checkpoints'])}", flush=True)
    elif args.command == 'worker':
        worker(args.reference_source.resolve(), args.transfer, args.out, args.gpu)
    else:
        run(args.reference_source.resolve(), args.transfer, args.out, args.gpus)
