"""Checked identities for the independent native TCP experiment."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
NAME = HERE.name
HPC = Path('/hpcwork/zk443626/robotics_thesis')
TRANSFER = HPC / 'transfer/xr1_claix_transfer_v1'
TRAIN = TRANSFER / 'dataset_v2/splits/train'
BASE = TRANSFER / 'pretrained/Xiaomi-Robotics-1-5B/model_states.pt'
LANGUAGE_SHA = '21d8ffbdbfec2f9833339faaf0c5818c85cd5a135dcf474fe2d3f76cda1cf34d'
CACHE_SHA = 'aabf3cae952aaf36fca827bf9d85c3df8430bbfc2aa8348b2feada797ddcff25'
STATS_SHA = '61bd6a455ea581ebd61b70e261df4379252fa00064b2bef21ea24880afaf83f3'
CPU_SCHEMA = 'xr1-native-motion6-claix-cpu-v3'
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
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def verify(path, expected):
    require(sha(path) == expected, f'SHA256 mismatch for {path}')


def write(path, value):
    """Atomically publish a receipt, rejecting an existing destination."""
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
            os.link(tmp, path)
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            tmp.unlink()


def write_receipt(path, value):
    write(path, value)
    with path.with_suffix(path.suffix + '.sha256').open('x') as stream:
        stream.write(f'{sha(path)}  {path.name}\n')
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def receipt(path):
    expected, name = path.with_suffix(path.suffix + '.sha256').read_text().split()
    require(name == path.name, f'Wrong receipt filename {name}')
    verify(path, expected)
    return read(path)


RECIPE = read(HERE / 'recipe.json')


def stats():
    from mibot.utils import doosan_native_tcp as nt

    path = HERE / 'native_stats.json'
    verify(path, STATS_SHA)
    result = read(path)
    require(result['schema'] == result['action_contract'] == nt.SCHEMA
            == RECIPE['action_contract'] == RECIPE['state_contract']
            and result['basis'] == 'Doosan_TCP_identity' and result['action_length'] == 30,
            'Native action/state contract mismatch')
    nt.validate_stats(*(result[key] for key in ('mean', 'std', 'q01', 'q99')))
    return result


def source_identity(generate=False):
    paths = sorted([p for p in (REPO / 'xr1/mibot').rglob('*.py')]
                   + [REPO / 'xr1/tests' / n for n in ('test_doosan_dataset.py', 'test_claix_replay.py')]
                   + [p for p in HERE.iterdir() if p.suffix in ('.py', '.sh', '.sbatch', '.json')
                      or p.name in ('historical_source.sha256', 'evaluator_reference.sha256')])
    files = {path.relative_to(REPO).as_posix(): sha(path) for path in paths}
    raw = ''.join(f'{value}  {name}\n' for name, value in files.items()).encode()
    manifest = HERE / 'SOURCE.sha256'
    if generate:
        manifest.write_bytes(raw)
    require(raw == manifest.read_bytes(), 'Runtime tree differs from SOURCE.sha256')
    return {'raw_source_manifest_sha256': sha(manifest), 'canonical_source_sha256': digest(files)}


def identity():
    corpus = read(HERE / 'corpus_receipt.json')
    return dict(experiment=NAME, **source_identity(), recipe_raw_sha256=sha(HERE / 'recipe.json'),
                recipe_sha256=digest(RECIPE), base_sha256=RECIPE['base_sha256'],
                initialization=RECIPE['initialization'], action_contract=RECIPE['action_contract'],
                state_contract=RECIPE['state_contract'], conditioning_contract=RECIPE['conditioning_contract'],
                conditioning_transformers=RECIPE['conditioning_transformers'],
                augmentation_contract=RECIPE['augmentation_contract'],
                stats_raw_sha256=STATS_SHA,
                train_d03_identity=stats()['train_data_manifest_sha256'],
                episode_receipt_raw_sha256=sha(HERE / 'episode_summary.json'),
                corpus_receipt_sha256=sha(HERE / 'corpus_receipt.json'),
                corpus_canonical_manifests={key: row['canonical_manifest_sha256']
                                            for key, row in corpus['splits'].items()},
                inventory_sha256=digest(read(HERE / 'inventory.json')),
                processor_sha256=digest(PROCESSOR), cache_manifest_sha256=CACHE_SHA,
                language_sha256=LANGUAGE_SHA)


def processor_identity():
    from transformers.utils.hub import cached_file

    require(os.environ.get('HF_HUB_OFFLINE') == os.environ.get('TRANSFORMERS_OFFLINE') == '1',
            'Use the offline processor/model environment')
    hub = Path(os.environ['HF_HOME']).resolve(strict=True)
    for name, expected in PROCESSOR.items():
        path = Path(cached_file('Qwen/Qwen3-VL-4B-Instruct', name,
                                local_files_only=True)).resolve(strict=True)
        require(path.is_relative_to(hub), 'Processor escaped approved cache')
        verify(path, expected)
    return PROCESSOR


def environment():
    cache = HPC / 'cache/frames_zip/v1'
    require(Path(os.environ['XR1_DOOSAN_ZIP_CACHE_ROOT']) == cache
            and not os.getenv('XR1_DOOSAN_OFFLINE_FRAME_ROOT')
            and os.environ.get('MAX_LENGTH') == str(RECIPE['pack_max_tokens'])
            and os.environ.get('WORLD_SIZE', '1') == '1', 'Unexpected cache, pack limit or world size')
    verify(cache / 'media_manifest.jsonl', CACHE_SHA)
    verify(TRANSFER / 'language/doosan_assembly_language_v2.yaml', LANGUAGE_SHA)
    verify(BASE, RECIPE['base_sha256'])
    processor_identity()
    versions = {package: importlib.metadata.version(package) for package in
                ('torch', 'transformers', 'mmengine', 'lightning', 'pytorch-optimizer', 'numpy', 'liger-kernel')}
    require(versions['transformers'] == RECIPE['conditioning_transformers'], 'Row SDPA Transformers version differs')
    return versions


if __name__ == '__main__':
    import sys

    require(sys.argv[1:] in (['generate'], ['verify']), 'Specify generate or verify')
    print(json.dumps(source_identity(generate=sys.argv[1] == 'generate'), sort_keys=True))
