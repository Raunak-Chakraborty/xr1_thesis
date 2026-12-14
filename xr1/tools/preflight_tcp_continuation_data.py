#!/usr/bin/env python3
"""Run the production train-only geometry/replay path on a CPU-local JSON mirror."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mibot.utils import tcp_continuation_contract as c
from mibot.utils.tcp_continuation_replay import prepare
from tools import prepare_tcp_expanded as historical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--schedule', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    p = c.parent
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    print('SOURCE_DIGEST=' + c.verify_source(), flush=True)
    rows, _, releases, masks = historical.train_inventory(a.train.resolve(strict=True))
    values, records = historical.check_schedule(a.schedule.resolve(strict=True), rows)
    perm = historical.permutation_identity(values)
    archived = p.read(c.KIT / 'archived_tcp_recipe.json')
    for key in ('positions_sha256', 'global_indices_sha256', 'first_24_dataset_indices'):
        p.require(perm[key] == archived['schedule_permutation'][key], 'Original replay drift: ' + key)
    p.require([r['release_frame'] for r in records] == releases, 'Original release audit differs')
    print(f'FROZEN_TRAIN_JSON=PASS episodes={len(rows)} frames={sum(r["frames"] for r in rows)}', flush=True)
    coverage = prepare(a.train.resolve(), values, records, rows, out)
    p.exclusive_json(out / 'coverage.json', coverage)
    fields = np.load(out / 'anchor_fields.npy', allow_pickle=False)
    draws = np.load(out / 'draws.npy', allow_pickle=False)
    first = fields[values[draws[:c.BATCH]]]
    ordinary = np.arange(c.BATCH) % 5 != 4
    eligible = (first[:, 6:8] >= 8).all(axis=1) & ordinary
    p.require(eligible.any(), 'No real H8 ordinary CPU probe in batch1')
    ordinary_global = values[draws[np.flatnonzero(eligible)[0]]]
    target_globals = values[draws.reshape(-1, 5)[:, 4]]
    quiet = fields[target_globals, 5].astype(bool)
    distinct = target_globals != ordinary_global
    p.require((quiet & distinct).any() and (~quiet & distinct).any(), 'Distinct B1 calibration samples missing')
    p.require((first[~ordinary, 0] == 1).all(), 'Real first batch targeted slots invalid')
    p.require(coverage['historical_task_groups'] == p.read(a.schedule.parent / 'schedule_report.json')['task_group_counts'],
              'Historical task quotas differ')
    for key in ('rotation_reference_audit', 'eligible_pool', 'target_unique', 'target_quiet', 'target_active',
                'axis_fallback_fraction', 'position_sha256', 'global_sha256', 'fields_sha256'):
        print(f'{key}={coverage[key]}', flush=True)
    print('FAILED_EPISODE_AUDIT=' + str(next(r['rotation_audit'] for r in coverage['source_episodes']
          if r['episode'] == 'cranfield_converted/angled_insertion/round_peg/episode_000003/episode_000003.json')), flush=True)
    print('ACTUAL_TRAIN_DATA_PREFLIGHT=PASS', flush=True)


if __name__ == '__main__':
    main()
