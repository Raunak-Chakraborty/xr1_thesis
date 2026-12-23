"""Submit only after CPU qualification, then export immutable every-4k checkpoints."""
import argparse
import fcntl
import getpass
import os
from pathlib import Path
import shutil
import subprocess

from contract import H, HERE, NAME, REPO, STEPS, identity, read, require, sha, stage_schedule, verify_schedule, write

MILESTONES = range(4000, 48001, 4000)


def receipt(prep, expected=None):
    if expected is None:
        expected = identity()
    path = prep / 'cpu_receipt.json'
    require(path.is_file() and (prep / 'cpu_receipt.json.sha256').is_file(), 'Missing independent CPU receipt')
    sha256 = sha(path)
    require((prep / 'cpu_receipt.json.sha256').read_text() == f'{sha256}  cpu_receipt.json\n',
            'CPU receipt checksum mismatch')
    obj = read(path)
    require(obj['schema'] == 'xr1-muon48-last2-cpu-v1' and obj['inputs'] == expected
            and obj['passed'] is True and str(obj['job_id']).isdigit()
            and obj['optimizer_updates'] == 3 and obj['gradient_tensor_count'] == 79
            and obj['full_model_batch'] == 1 and obj['packed_batch'] == 24
            and obj['objective_repeat_batch'] == 96 and obj['exact_lightning_resume'] is True
            and obj['exact_full_weight_cpu_resume'] is True and obj['frozen_exact'] is True
            and obj['auxiliary_gradient_path'] is True
            and obj['world_size'] == 1 and obj['peak_rss_kib'] > 0,
            'Invalid, incomplete, or stale independent CPU receipt')
    return obj | {'sha256': sha256}


def ready_source():
    identity()
    require(not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=normal'],
                                       cwd=REPO, text=True).strip(),
            'Dispatch requires a clean committed source checkout')
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()


def require_under(path, kind):
    base = (H / kind / NAME).resolve()
    require(path.is_absolute() and path.resolve().parent == base,
            f'Use an isolated child of {base}')


def submit(prep, run, mode):
    source_commit = ready_source()
    require_under(prep, 'preparations')
    require_under(run, 'runs')
    cpu = receipt(prep)
    logs = H / 'logs' / NAME / run.name
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / '.dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dispatch(prep, run, mode, source_commit, cpu, logs)


def dispatch(prep, run, mode, source_commit, cpu, logs):
    active = subprocess.check_output(
        ['squeue', '--noheader', '--user', getpass.getuser(), '--name', 'xr1_muon_l2_48k', '--format', '%Z'],
        text=True).splitlines()
    require(not any(line.strip() and Path(line.strip()).resolve() == run.resolve() for line in active),
            'A training job is already pending or running for this root')
    if mode == 'fresh':
        if run.exists():
            require({p.name for p in run.iterdir()} == {'schedules', 'segments'}
                    and not any((run / 'segments').iterdir()), 'Fresh run root has already been used')
            verify_schedule(run)
        else:
            run.mkdir(parents=True, exist_ok=False)
            (run / 'segments').mkdir()
            stage_schedule(run)
        parent = ''
    else:
        saved = [read(p) for p in (run / 'segments').glob('*/final_receipt.json')]
        require(saved, 'No verified graceful parent available for continuation')
        latest = max(saved, key=lambda x: x['global_step'])
        require(latest['global_step'] < STEPS and latest['inputs'] == cpu['inputs']
                and latest['cpu_receipt_sha256'] == cpu['sha256'], 'Run completed or preparation changed')
        parent = latest['checkpoint']
        require(sha(parent) == latest['sha256'], 'Graceful checkpoint checksum mismatch')
    cmd = ['sbatch', '--parsable', f'--chdir={run}',
           f'--output={logs}/h100-%j.out', f'--error={logs}/h100-%j.err',
           str(HERE / 'train_only.sbatch'), str(REPO), str(prep), str(run), source_commit, mode, parent]
    print(subprocess.check_output(cmd, text=True).strip())


def selection(run):
    records = [read(p) for p in (run / 'segments').glob('*/final_receipt.json')]
    require(records, 'No verified final checkpoint receipt')
    record = max(records, key=lambda x: x['global_step'])
    first64 = read(run / 'first64.json')
    require(record['finished_target'] is True and record['global_step'] == STEPS
            and record['inputs'] == identity() and sha(record['checkpoint']) == record['sha256']
            and first64['inputs'] == record['inputs'] and first64['step'] == 64,
            'Training target or verified final provenance is missing')
    return record


def export(run, out, *, copy_checkpoints=False):
    import torch
    from checkpoint import check_checkpoint

    require_under(run, 'runs')
    require_under(out, 'exports')
    final = selection(run)
    selected, lines = [], []
    for step in MILESTONES:
        name = f'motion-{step:06d}.ckpt'
        source = run / 'trials' / NAME / 'checkpoints' / name
        ck = torch.load(source, map_location='cpu', mmap=True, weights_only=False)
        require(check_checkpoint(ck, final['inputs']) == step, f'Checkpoint step mismatch: {name}')
        del ck
        relative = f'checkpoints/{name}'
        h = sha(source)
        selected.append((source, dict(file=relative, sha256=h, step=step)))
        lines.append(f'{h}  {relative}\n')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'checkpoints').mkdir()
    for source, row in selected:
        destination = out / row['file']
        if copy_checkpoints:
            shutil.copyfile(source, destination)
        else:
            os.link(source, destination)
        require(sha(destination) == row['sha256'], f'Exported checkpoint checksum mismatch: {destination}')
    manifest = out / 'CHECKPOINTS.sha256'
    manifest.write_text(''.join(lines))
    index = out / 'candidates.json'
    write(index, dict(schema='xr1-muon48-last2-export-v1', inputs=final['inputs'],
                      final=final, checkpoints=[row for _, row in selected]))
    (out / 'MANIFEST.sha256').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in (index, manifest)))


def exported(out, *, verify_files):
    index = read(out / 'candidates.json')
    require(index['schema'] == 'xr1-muon48-last2-export-v1' and index['inputs'] == identity(),
            'Foreign evaluation transfer')
    require((out / 'MANIFEST.sha256').read_text() == ''.join(
        f'{sha(out / name)}  {name}\n' for name in ('candidates.json', 'CHECKPOINTS.sha256')),
        'Transfer manifest checksum mismatch')
    require([row['step'] for row in index['checkpoints']] == list(MILESTONES),
            'Transfer milestone inventory mismatch')
    for row in index['checkpoints']:
        require(row['file'] == f"checkpoints/motion-{row['step']:06d}.ckpt",
                'Unexpected checkpoint path in export')
        if verify_files:
            require(sha(out / row['file']) == row['sha256'], f'Checkpoint checksum mismatch: {row}')
    require((out / 'CHECKPOINTS.sha256').read_text() == ''.join(
        f"{r['sha256']}  {r['file']}\n" for r in index['checkpoints']), 'Checkpoint manifest differs from index')
    return index


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('receipt', 'submit'):
        p = commands.add_parser(name)
        p.add_argument('prep', type=Path)
        if name == 'submit':
            p.add_argument('run', type=Path)
            p.add_argument('mode', choices=('fresh', 'resume'))
    p = commands.add_parser('export')
    p.add_argument('run', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--copy-checkpoints', action='store_true')
    a = parser.parse_args()
    if a.command == 'receipt':
        print(receipt(a.prep))
    elif a.command == 'submit':
        submit(a.prep, a.run, a.mode)
    else:
        export(a.run, a.out, copy_checkpoints=a.copy_checkpoints)
