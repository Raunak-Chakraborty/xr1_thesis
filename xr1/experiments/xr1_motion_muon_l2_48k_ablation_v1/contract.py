"""Source, data, and recipe identities for the original Muon48 ablation."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
NAME = HERE.name
BASE_SHA = '94d55a79122050a654b379664b644e874ff90d64ccd30a6a633f816555bcecf7'
SCHEDULE_SHA = '6f76453e8f92443532cdd4c3c082409aea1144c7900b1c66df54a5caa89e0a79'
LANGUAGE_SHA = '21d8ffbdbfec2f9833339faaf0c5818c85cd5a135dcf474fe2d3f76cda1cf34d'
CONFIG_SHA = '8f7bedb153ce13058a329bf7c2562ef21ee62234d83225354d6e5491bd42092d'
PLAN_SHA = 'e991a00f1f9b94e57ed4fbc3fec7735c88732f44589ba481feba62c9961f6c66'
POPULATION_SHA = '623091538722d7184c47426ebeb8b99e4c45a803592dc2d2184cb8b233d23b86'
CACHE_SHA = 'aabf3cae952aaf36fca827bf9d85c3df8430bbfc2aa8348b2feada797ddcff25'
H = Path('/hpcwork/zk443626/robotics_thesis')
FROZEN_SCHEDULE = H / 'runs/xr1_motion_muon_l1_20261119_161501/schedules/natural/sample_global_indices.npy'
STEPS, BATCH, SEED, WORKERS = 48284, 24, 42, 4
HISTORICAL = '96b61e5a41298685c4f0bc249658f787aad4a8c4'
PEAKS = (7.5e-5, 2e-5, 2e-5)
GROUPS = ('muon_hidden_matrix', 'adamw_decay', 'adamw_no_decay')
AUX = ('state_projector_choice', 'action_projector_choice', 'score_projector_choice')
PROCESSOR = {
    'chat_template.json': '6f8a6a55027e3da5160105556cda5dd69f6423f1c32645f6730d32de7773d0c4',
    'config.json': 'edac7703329133edfc53e46ac0081835144c99d7eebf28b71c732694d435224d',
    'preprocessor_config.json': '27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516',
    'tokenizer.json': 'a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7',
    'tokenizer_config.json': 'c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399',
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write(path, value):
    """Publish a complete receipt without replacing another attempt."""
    import tempfile
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(value, f, sort_keys=True, indent=2)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink()


def verify_bytes(path, expected):
    require(sha(path) == expected, f'SHA256 mismatch for {path}')


def config():
    verify_bytes(HERE / 'inherited_config.json', CONFIG_SHA)
    return read(HERE / 'inherited_config.json')


def source_paths():
    return sorted(
        [p for p in (REPO / 'xr1/mibot').rglob('*.py')]
        + [REPO / 'xr1/tools' / p for p in (
            'run_fresh_balanced_campaign.py', 'run_natural_longrun.py', 'run_motion_muon_longrun.py')]
        + [REPO / 'xr1/tests/test_claix_replay.py']
        + [p for p in HERE.iterdir() if p.suffix in ('.py', '.sh', '.sbatch', '.json')
           or p.name in ('historical_source.sha256', 'evaluator_reference.sha256')]
    )


def source_identity(*, generate=False):
    files = {p.relative_to(REPO).as_posix(): sha(p) for p in source_paths()}
    manifest = HERE / 'SOURCE.sha256'
    raw = ''.join(f'{value}  {name}\n' for name, value in files.items()).encode()
    if generate:
        manifest.write_bytes(raw)
    require(manifest.read_bytes() == raw, 'Source manifest does not match the execution tree')
    return dict(raw_manifest_sha256=sha(manifest), canonical_source_sha256=digest(files))


def profile(n):
    return dict(name=NAME if n == 2 else 'motion_muon_l1', kind='hybrid_muon',
                adamw_lr=PEAKS[1], muon_lr=PEAKS[0], last_n=n, sampler='natural')


def motion_settings(n):
    p = profile(n)
    return dict(initialization='released_pretrained_only', pretrained_sha256=BASE_SHA,
                language_sha256=LANGUAGE_SHA, schedule_sha256=SCHEDULE_SHA, trial_id=p['name'],
                optimizer_kind=p['kind'], adamw_lr=p['adamw_lr'], muon_lr=p['muon_lr'],
                warmup_steps=500, schedule_total_steps=STEPS, trainable_last_n=n)


def identity():
    recipe = read(HERE / 'recipe.json')
    inventory = read(HERE / 'inventory.json')['last2']
    return dict(experiment=NAME, **source_identity(), recipe_sha256=digest(recipe),
                inherited_config_sha256=CONFIG_SHA, base_sha256=BASE_SHA,
                language_sha256=LANGUAGE_SHA, sampling_sha256=SCHEDULE_SHA, motion_manifest_sha256=PLAN_SHA,
                train_population_sha256=POPULATION_SHA, zip_manifest_sha256=CACHE_SHA,
                inventory_sha256=digest(inventory), selected_keys_sha256=inventory['selected_keys_sha256'],
                routing_sha256=inventory['routing']['sha256'],
                motion_config_sha256=digest(motion_settings(2)))


def stage_schedule(root, schedule=FROZEN_SCHEDULE):
    from shutil import copyfile
    verify_bytes(schedule, SCHEDULE_SHA)
    plan = HERE / 'motion_focus_manifest.json'
    verify_bytes(plan, PLAN_SHA)
    dest = root / 'schedules/natural'
    dest.mkdir(parents=True, exist_ok=False)
    copyfile(schedule, dest / 'sample_global_indices.npy')
    copyfile(plan, dest / 'motion_focus_manifest.json')


def verify_schedule(root):
    from mibot.utils.doosan_motion_focus import MotionFocusPlan
    plan_dir = root / 'schedules/natural'
    verify_bytes(plan_dir / 'motion_focus_manifest.json', PLAN_SHA)
    verify_bytes(plan_dir / 'sample_global_indices.npy', SCHEDULE_SHA)
    plan = MotionFocusPlan(plan_dir)
    require(len(plan.indices) == BATCH * STEPS and int(plan.indices.min()) >= 0,
            'Invalid schedule length or negative index')
    return plan


def population(root, plan):
    """Match JsonDataset._json_files ordering, lengths and exact JSON bytes."""
    from glob import glob
    root = Path(root).resolve(strict=True)
    files = sorted(glob(str(root / '**/*.json'), recursive=True))
    counts, records = [], []
    offset = 0
    for name in files:
        p = Path(name)
        raw = p.read_bytes()
        count = int(json.loads(raw)['num_frames'])
        counts.append(count)
        records.append([p.resolve().relative_to(root).as_posix(), count, offset,
                        hashlib.sha256(raw).hexdigest()])
        offset += count
    require(digest(records) == POPULATION_SHA, 'Historical training population or JSON bytes changed')
    plan.sampling_indices(files, counts, root, BATCH * STEPS)
    return dict(episodes=len(files), frames=offset, sha256=digest(records))


def native_inputs(root, *, full_population):
    conf = config()
    params = conf['model']['params']
    plan = verify_schedule(root)
    verify_bytes(params['pretrained'], BASE_SHA)
    verify_bytes(H / 'transfer/xr1_claix_transfer_v1/language/doosan_assembly_language_v2.yaml', LANGUAGE_SHA)
    verify_bytes(Path(os.environ['XR1_DOOSAN_ZIP_CACHE_ROOT']) / 'media_manifest.jsonl', CACHE_SHA)
    require(not os.environ.get('XR1_DOOSAN_OFFLINE_FRAME_ROOT'), 'Unexpected PNG override')
    require(os.environ.get('MAX_LENGTH') == '12288', 'Tokenizer pack limit drift')
    if full_population:
        return population(conf['data']['params']['train_datasets']['paths'][0], plan)


def framework_versions():
    return {package: importlib.metadata.version(package) for package in
            ('torch', 'lightning', 'transformers', 'mmengine', 'pytorch-optimizer', 'numpy', 'liger-kernel')}


def processor_identity():
    from transformers.utils.hub import cached_file
    hub = Path(os.environ['HF_HOME']).resolve(strict=True)
    for name, value in PROCESSOR.items():
        path = Path(cached_file('Qwen/Qwen3-VL-4B-Instruct', name,
                                local_files_only=True)).resolve(strict=True)
        require(path.is_relative_to(hub), 'Processor escaped approved cache')
        verify_bytes(path, value)
    return PROCESSOR


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('verify', 'generate'))
    args = parser.parse_args()
    print(json.dumps(source_identity(generate=args.action == 'generate'), sort_keys=True))
