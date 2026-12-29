"""Read-only membership, relocation, and independent train-stat verification."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from contract import CACHE_SHA, HERE, HPC, TRAIN, digest, read, require, stats, verify
from mibot.utils import doosan_native_tcp as nt


def records(split):
    receipt = HERE / 'episode_summary.json'
    verify(receipt, '5688a94910d535f278ff8c32e6a01337d38df096221a4c42f551ee7a70a03336')
    rows = [r for r in read(receipt) if r['split'] == split]
    expected = {'train': (255, 289415), 'val': (34, 34613)}[split]
    result = {r['episode']: r for r in rows}
    require(len(result) == len(rows) == expected[0]
            and sum(r['valid_starts'] for r in rows) == expected[1], 'Frozen episode receipt differs')
    return result


def bind_audited_split(root, split, *, claix=False):
    """Verify staged bytes against the accepted receipt without re-auditing geometry."""
    root = root.resolve(strict=True)
    corpus = read(HERE / 'corpus_receipt.json')
    row = corpus['splits'][split]
    frozen = records(split)
    expected = {name: record['source_sha256'] for name, record in frozen.items()}
    require(len(expected) == row['episodes'] == row['raw_D03_exact']
            and digest(sorted(expected.items())) == row['raw_manifest_sha256'],
            f'{split} raw identity differs between the qualified receipts')
    if claix:
        require(root == (Path(corpus['dataset_root']) / split).resolve(strict=True) and corpus['job_id'] == 7105850
                and corpus['state'] == 'COMPLETED' and corpus['exit_code'] == '0:0'
                and corpus['canonical_manifests_match_workstation'] is True
                and corpus['cache'] == dict(root=str(HPC / 'cache/frames_zip/v1'), entries=646,
                                            media_manifest_sha256=CACHE_SHA),
                'CLAIX corpus or cache receipt differs')
    paths = {p.relative_to(root).as_posix(): p for p in root.rglob('*.json')}
    require(set(paths) == set(expected), f'{split} episode membership differs')
    for name in sorted(paths):
        require(paths[name].resolve(strict=True).is_relative_to(root), f'Episode escaped its split: {name}')
        verify(paths[name], expected[name])
    return dict(root=str(root), receipt_job_id=corpus['job_id'],
                raw_manifest_sha256=row['raw_manifest_sha256'],
                canonical_manifest_sha256=row['canonical_manifest_sha256'],
                episodes=row['episodes'], frames=row['frames'], valid_starts=row['valid_starts'],
                full_windows=row['full_windows'], relocations={})


def episode_paths(episode, relative):
    """Normalize only absolute camera roots with unchanged split-relative camera suffixes."""
    canonical = copy.deepcopy(episode)
    sources = {}
    for camera in ('external_camera_2', 'tcp_camera'):
        entries = canonical['videos'][camera]
        require(len(entries) == 1, f'Unexpected number of views for {camera}')
        path = Path(entries[0]['path'])
        tail = Path(relative).parent / 'videos' / f'{camera}.mp4'
        require(path.is_absolute() and '..' not in path.parts
                and path.parts[-len(tail.parts):] == tail.parts, f'Unexpected camera path {path}')
        sources[camera] = str(path)
        entries[0]['path'] = tail.as_posix()
    return digest(canonical), sources


def episode_identity(path, rel, row, originals):
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    episode = json.loads(raw)
    canonical, paths = episode_paths(episode, rel)
    expected = row['source_sha256']
    provenance = None
    if actual != expected:
        require(originals is not None, f'Relocated {rel} requires D03-byte original for provenance')
        baseline = originals / rel
        require(baseline.resolve(strict=True).is_relative_to(originals.resolve(strict=True)),
                f'Original episode escaped its root: {rel}')
        original = baseline.read_bytes()
        require(hashlib.sha256(original).hexdigest() == expected, f'Untrusted original {rel}')
        original_canonical, original_paths = episode_paths(json.loads(original), rel)
        require(canonical == original_canonical and paths != original_paths,
                f'Relocated episode differs outside the camera roots: {rel}')
        provenance = dict(original_sha256=expected, original_paths=original_paths, relocated_paths=paths)
    return episode, dict(raw_sha256=actual, canonical_sha256=canonical, relocation=provenance)


def verify_population(root, *, split='train', originals=None, recompute=False, cache_manifest=None):
    require(not recompute or split == 'train', 'Only train may supply statistics')
    if root.name == 'test':
        raise ValueError('Use the frozen train or validation population')
    root = root.resolve(strict=True)
    frozen = records(split)
    paths = {p.relative_to(root).as_posix(): p for p in root.rglob('*.json')}
    require(set(paths) == set(frozen), f'{split} episode membership differs')
    baseline = digest(sorted((n, r['source_sha256']) for n, r in frozen.items()))
    if split == 'train':
        require(baseline == stats()['train_data_manifest_sha256'], 'D03 train manifest digest differs')
    cache_keys = None
    if cache_manifest is not None:
        with cache_manifest.open() as stream:
            cache_keys = {row['original_source_path'] for row in map(json.loads, stream)}
    count = np.zeros(30, dtype=np.int64)
    sums = np.zeros((30, 6), dtype=np.float64)
    squares = np.zeros_like(sums)
    joints = []
    observed = {}
    for i, rel in enumerate(sorted(paths), 1):
        path = paths[rel]
        require(path.resolve(strict=True).is_relative_to(root), f'Episode escaped its split: {rel}')
        episode, observed[rel] = episode_identity(path, rel, frozen[rel], originals)
        if cache_keys is not None:
            _, media = episode_paths(episode, rel)
            relocation = observed[rel]['relocation']
            if relocation:
                media = relocation['original_paths']
            require(set(media.values()) <= cache_keys, f'No existing cache mapping for {rel}')
        lens = nt.lengths(episode)
        counts = [int(np.count_nonzero(lens >= h)) for h in range(1, 31)]
        require(len(lens) == frozen[rel]['rows'] and counts == frozen[rel]['counts_by_horizon'],
                f'Native eligibility differs for {rel}')
        count += counts
        if recompute:
            pr = episode['proprios']
            p = np.asarray(pr['tcp_pos'], dtype=np.float64)
            q = nt.quat(pr['tcp_rotvec'])
            joint = np.asarray(pr['joint_pos'], dtype=np.float64)
            grip = np.asarray(pr['gripper'], dtype=np.float64)
            nt.pack_state(joint, grip)
            require(p.shape == (len(lens), 3) and q.shape == (len(lens), 4)
                    and np.isfinite(p).all() and np.isfinite(q).all(), f'Invalid measured TCP {rel}')
            joints.append(joint[lens > 0])
            for h in range(1, 31):
                s = np.flatnonzero(lens >= h)
                z = nt.encode(p[s], q[s], p[s + h], q[s + h]).astype(np.float32).astype(np.float64)
                sums[h - 1] += z.sum(axis=0)
                squares[h - 1] += (z * z).sum(axis=0)
        if i % 25 == 0 or i == len(paths):
            print(f'NATIVE_POPULATION {split} {i}/{len(paths)}', flush=True)

    result = dict(episodes=len(paths), counts=count.tolist(), d03_source_manifest_sha256=baseline,
                  actual_raw_manifest_sha256=digest({n: r['raw_sha256'] for n, r in observed.items()}),
                  canonical_episode_manifest_sha256=digest({n: r['canonical_sha256'] for n, r in observed.items()}),
                  relocations={n: r['relocation'] for n, r in observed.items() if r['relocation']})
    if recompute:
        frozen_stats = stats()
        require(count.tolist() == frozen_stats['counts_by_horizon'], 'Train-only horizon counts differ')
        mean = sums / count[:, None]
        std = np.sqrt(np.maximum(squares / count[:, None] - mean ** 2, 0))
        quantiles = np.quantile(np.concatenate(joints), [.01, .99], axis=0)
        errors = {}
        for key, actual in zip(('mean', 'std', 'q01', 'q99'), (mean, std, *quantiles), strict=True):
            target = np.asarray(frozen_stats[key], dtype=np.float32)[..., :6]
            computed = np.asarray(actual, dtype=np.float32).reshape(target.shape)
            np.testing.assert_array_max_ulp(computed, target, maxulp=1)
            errors[key] = float(np.abs(computed - target).max())
        result['statistics'] = dict(max_abs_float32_error=errors, tolerance_ulp=1,
                                    population='train-only eligible starts, all valid horizons')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path, nargs='?', default=TRAIN)
    parser.add_argument('--originals', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify_population(args.root, originals=args.originals, recompute=True),
                     sort_keys=True))
