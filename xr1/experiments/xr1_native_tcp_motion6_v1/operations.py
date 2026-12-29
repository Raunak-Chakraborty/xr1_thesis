"""Native checkpoint export and offline transfer validation."""
import argparse
import os
from pathlib import Path
import re
import shutil

from contract import HPC, RECIPE, identity, receipt, require, sha, verify, write_receipt

EXPORT = 'xr1-native-motion6-evaluation-export-v1'


def verify_entries(rows, step):
    require(type(step) is int and 1 <= step <= RECIPE['steps'] and rows and rows[-1]['step'] == step
            and [r['step'] for r in rows] == sorted({r['step'] for r in rows}), 'Export step coverage differs')
    for row in rows:
        number = row['step']
        require(type(number) is int and 1 <= number <= step and (
            row['file'] == f'checkpoints/native-{number:06d}.ckpt' or
            (number == step and row['file'] == f'checkpoints/native-{number:06d}-final.ckpt'))
            and re.fullmatch('[0-9a-f]{64}', row['sha256']), 'Invalid native checkpoint export entry')


def export(run, out, every):
    from checkpoint import load, validate

    require(run.resolve().parent == (HPC / 'runs/xr1_native_tcp_motion6_v1').resolve()
            and out.resolve().parent == (HPC / 'exports/xr1_native_tcp_motion6_v1').resolve(),
            'Use the native run and export namespaces')
    final = receipt(run / 'final_receipt.json')
    require(final['schema'] == 'xr1-native-motion6-final-v1' and final['binding']['identity'] == identity(),
            'Run final receipt differs from this source')
    step = final['completed_step']
    interval = RECIPE['checkpoint_every']
    require(every > 0 and every % interval == 0, 'Export interval must be a milestone multiple')
    all_rows = final['milestones']
    require([r['step'] for r in all_rows] == list(range(interval, step + 1, interval)),
            'Missing milestone receipt')
    if not all_rows or all_rows[-1] != final['final']:
        all_rows = all_rows + [final['final']]
    verify_entries(all_rows, step)
    chosen = [r for r in all_rows if r['step'] % every == 0 or r['step'] in (interval, 30000, step)]
    out.mkdir(exist_ok=False)
    (out / 'checkpoints').mkdir()
    for row in chosen:
        src = run / row['file']
        verified = receipt(src.with_suffix('.json'))
        require(verified == row, 'Checkpoint ledger differs')
        verify(src, row['sha256'])
        require(validate(load(src), final['binding']) == row['step'], 'Checkpoint step differs')
        try:
            os.link(src, out / row['file'])
        except OSError as err:
            import errno
            if err.errno != errno.EXDEV:
                raise
            shutil.copyfile(src, out / row['file'])
        verify(out / row['file'], row['sha256'])
        print(f'NATIVE_EXPORT {row["file"]}', flush=True)
    (out / 'CHECKPOINTS.sha256').write_text(''.join(f'{r["sha256"]}  {r["file"]}\n' for r in chosen))
    write_receipt(out / 'candidates.json', dict(schema=EXPORT, binding=final['binding'],
                  completion=final['reason'], completed_step=step, checkpoints=chosen,
                  training_receipt_sha256=sha(run / 'final_receipt.json')))


def exported(directory, *, verify_files=True):
    result = receipt(directory / 'candidates.json')
    require(result['schema'] == EXPORT and result['binding']['identity'] == identity(),
            'Transfer belongs to a different experiment or source')
    rows = result['checkpoints']
    verify_entries(rows, result['completed_step'])
    expected = ''.join(f'{r["sha256"]}  {r["file"]}\n' for r in rows)
    require((directory / 'CHECKPOINTS.sha256').read_text() == expected, 'Transfer checksum manifest differs')
    if verify_files:
        for row in rows:
            verify(directory / row['file'], row['sha256'])
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--every', type=int, default=4000)
    a = p.parse_args()
    export(a.run, a.output, a.every)
