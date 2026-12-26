"""Approved workstation paths and offline source, hardware and asset qualification."""
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys

from artifacts import HERE, contained, digest, manifest, read, require, sha, verify, verify_manifest
from corpus import episodes, index, media_inventory, selection, validate_indices
from historical import ARRAY_SHA, legacy_config
from reference.gpu_guard import gpu_guard_shared


SSD = Path("/mnt/robotics_ssd/ktt_rc_robotics_thesis")
PYTHON = Path("/home/ktt_rc/miniforge3/envs/xr1_inference_py311/bin/python")
INVENTORY = {p["label"]: p for p in read(HERE / "reference/workstation_inventory.json")["paths"]}
BASE_SHA = "94d55a79122050a654b379664b644e874ff90d64ccd30a6a633f816555bcecf7"
MUON_SHA = "bb8d162332649304d6ef024a8bb604bed19abac82b2f8718c006c2cd06068125"
NATIVE_KIT = "xr1/experiments/xr1_native_tcp_motion6_v1"
NATIVE_RAW = "18cc042f0d654715ae7dba8855dd2ac22bf805798dfa92b961b036bec42dc671"
NATIVE_CANON = "2402b6aeeb3189bf7d5f05971e2651a4269c6bad76a0e7944b78e445225ced19"
NATIVE_RECIPE = "c89e2db15ddbee43842c0b1c33b7f477a51102499466fa83610fca3c9df92b0d"
LEGACY_COMMIT = "96b61e5a41298685c4f0bc249658f787aad4a8c4"
PIN = "5fb64418976b31c633f8521ee256c9ce1401c7d4"
GPU_UUIDS = {"0": "GPU-661c3d58-8bfb-cc8f-83cc-e82530091ac1",
             "1": "GPU-ffed3e23-4a04-ff05-56ca-7922001fe387"}
PROCESSOR = {
    "chat_template.json": "6f8a6a55027e3da5160105556cda5dd69f6423f1c32645f6730d32de7773d0c4",
    "config.json": "edac7703329133edfc53e46ac0081835144c99d7eebf28b71c732694d435224d",
    "preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    "tokenizer.json": "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7",
    "tokenizer_config.json": "c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399",
}


def asset(label):
    return Path(INVENTORY[label]["path"])


def source(root, family):
    root = Path(root).resolve(strict=True)
    if family == "muon48":
        entries = read(HERE / "reference/legacy_identity.json")["source_sha256"]
        require({p.relative_to(root).as_posix() for p in (root / "mibot").rglob("*.py")} == set(entries),
                "Historical isolated mibot inventory differs")
        verify_manifest(root, entries)
        return dict(root=str(root), pythonpath=[str(root)], canonical=digest(entries), training_commit=LEGACY_COMMIT)
    path = contained(root, f"{NATIVE_KIT}/SOURCE.sha256")
    verify(path, NATIVE_RAW)
    entries = manifest(path)
    require(digest(entries) == NATIVE_CANON, "Native canonical source differs")
    native_names = {p.relative_to(root).as_posix() for p in (root / "xr1/mibot").rglob("*.py")}
    require(native_names == {k for k in entries if k.startswith("xr1/mibot/")},
            "Native mibot inventory differs")
    verify_manifest(root, entries)
    verify(contained(root, f"{NATIVE_KIT}/recipe.json"), NATIVE_RECIPE)
    return dict(root=str(root), pythonpath=[str(root / NATIVE_KIT), str(root / "xr1")],
                raw_manifest=NATIVE_RAW, canonical=NATIVE_CANON, recipe=NATIVE_RECIPE)


def environment(identity, uuid=""):
    result = dict(os.environ)
    unset = {"XR1_DOOSAN_ZIP_CACHE_ROOT", "XR1_DOOSAN_OFFLINE_FRAME_ROOT", "HUGGINGFACE_HUB_CACHE",
             "HF_HUB_CACHE", "TRANSFORMERS_CACHE", "HF_ASSETS_CACHE", "PYTHONSTARTUP",
             "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"}
    for key in unset:
        result.pop(key, None)
    result.update(PYTHONPATH=os.pathsep.join(identity["pythonpath"]), HF_HOME=str(asset("hf_home")),
                  HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", USE_TF="0",
                  CUDA_VISIBLE_DEVICES=uuid, MAX_LENGTH="12288", TOKENIZERS_PARALLELISM="false",
                  PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1",
                  OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4")
    if len(identity["pythonpath"]) == 2:
        result["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    return result


def namespace(identity, family):
    import mibot
    expected = Path(identity["root"]) / ("xr1/mibot" if family == "native" else "mibot")
    for name, module in tuple(sys.modules.items()):
        if name == "mibot" or name.startswith("mibot."):
            require(getattr(module, "__file__", None) and Path(module.__file__).resolve().is_relative_to(expected),
                    f"Model namespace escaped source: {name}")
    if family == "native":
        expected = Path(identity["root"]) / NATIVE_KIT
        for name in ("checkpoint", "contract", "inference", "operations", "model"):
            if name in sys.modules:
                require(Path(sys.modules[name].__file__).resolve().parent == expected,
                        f"Native experiment module escaped source: {name}")


def gpu_guard(index, *, worker=False, min_free=16384):
    """Bind the physical GPU and require free memory. Other processes are reported, never a blocker."""
    uuid = gpu_guard_shared(index, worker=worker, min_free=min_free)
    require(uuid == GPU_UUIDS[str(index)], f"Unexpected physical workstation GPU {index}: {uuid}")
    if min_free:
        rows = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
                                        "--format=csv,noheader,nounits"], text=True).splitlines()
        for row in rows:
            fields = [item.strip() for item in row.split(",", 3)]
            if len(fields) == 4 and fields[0] == uuid and fields[1] != str(os.getpid()):
                print(f"GPU {index} also used by pid {fields[1]} {fields[2]} {fields[3]} MiB; continuing", flush=True)
    return uuid


def gpu_inventory():
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name,memory.free,memory.total,driver_version",
                                   "--format=csv,noheader,nounits"], text=True).splitlines()
    require(len(rows) == 2, "Expected two physical A5000 GPUs")
    return dict(uuids={k: gpu_guard(int(k)) for k in GPU_UUIDS}, observed=rows)


def processor_identity():
    from transformers.utils.hub import cached_file

    hub_path = asset("hf_home").resolve(strict=True)
    require(Path(os.environ["HF_HOME"]).resolve(strict=True) == hub_path, "Wrong model cache root")
    local = asset("processor").resolve(strict=True)
    paths = {}
    for name, checksum in PROCESSOR.items():
        path = Path(cached_file("Qwen/Qwen3-VL-4B-Instruct", name, local_files_only=True)).resolve(strict=True)
        require(path.is_relative_to(hub_path), f"Processor cache escaped HF_HOME: {path}")
        verify(path, checksum)
        paths[name] = str(path)
        if name != "config.json":
            verify(contained(local, name), checksum)
    if (local / "config.json").is_file():
        verify(contained(local, "config.json"), PROCESSOR["config.json"])
    return dict(files=PROCESSOR, hf_paths=paths, local=str(local), hf=str(hub_path))


def evaluator_identity():
    files = manifest(HERE / "SOURCE.sha256")
    verify_manifest(HERE, files)
    return dict(manifest=sha(HERE / "SOURCE.sha256"), canonical=digest(files))


def identify_archives():
    checks = {}
    for label in ("gen_evaluator", "expanded_evaluator", "tcp_continuation_checkpoint", "tcp_continuation_device",
                  "tcp_continuation_metrics", "tcp_expanded_checkpoint", "sourcefix", "launch", "tcp_foreground"):
        p = asset(label)
        live = sha(p) if p.is_file() else None
        inventory = INVENTORY[label]["sha256"]
        require(live == inventory, f"Live archival source missing or drifted: {label}: {p}")
        checks[label] = dict(path=str(p), workstation_inventory_sha256=inventory, live=live)
    checks["gen_evaluator"]["pinned_commit_sha256"] = (
        "b6a43ef9f96760bc0d713d69ae706f19e0b5560c6059b57be3e6db911bef0428")
    require(checks["gen_evaluator"]["live"] == checks["gen_evaluator"]["pinned_commit_sha256"],
            "Workstation Gen/Align entrypoint differs from the pinned commit")
    checks["gen_evaluator"]["inventory_warning"] = "Separate historical reference differs from pinned/live entrypoint"
    checks["gen_evaluator"]["historical_reference_sha256"] = (
        "d366b68a0c2a4fa9e1bec9a798d895746427d69e43e26d2886b3b3064903e4e6")
    return checks


def runtime_versions():
    return {k: importlib.metadata.version(k) for k in (
        "torch", "transformers", "numpy", "lightning", "Pillow", "decord")}


def workstation_identity(out, family, source_root):
    require(Path(sys.executable).absolute() == PYTHON, f"Use the workstation Python: {PYTHON}")
    require(SSD.parent.is_mount(), f"SSD must be mounted: {SSD.parent}")
    require(out.resolve().is_relative_to(SSD / "xr1_offline_evaluation/xr1_offline_correction_eval_v1"),
            "Workstation outputs must use the dedicated evaluator namespace")
    free = shutil.disk_usage(out).free
    require(free >= 8 * 2**30, "Need at least 8 GiB for evaluation artifacts")
    identity = source(source_root, family)
    config_path, base, arrays = (asset(k) for k in ("historical_config", "released_base", "reference476"))
    legacy_config(config_path)
    verify(base, BASE_SHA)
    verify(arrays, ARRAY_SHA)
    windows = selection(asset("selection476"))
    train_root, val_root = (asset("splits") / k for k in ("train", "val"))
    train, val = index(train_root), index(val_root)
    observations = {ep.name: ep for ep in episodes(val_root, val)}
    validate_indices(windows, observations)
    media = media_inventory(observations, asset("converted"))
    versions = runtime_versions()
    require(versions["transformers"] == "4.57.1" and versions["torch"].split("+")[0] == "2.8.0",
            "Workstation Torch/Transformers versions differ from inventory")
    return dict(source=identity, evaluator=evaluator_identity(), archive_sources=identify_archives(),
                base=dict(path=str(base), sha256=BASE_SHA), arrays=dict(path=str(arrays), sha256=ARRAY_SHA),
                config=dict(path=str(config_path), sha256=sha(config_path)),
                selection=dict(path=str(asset("selection476")), sha256=sha(asset("selection476"))),
                splits=dict(train=train, val=val), media=media, versions=versions,
                gpu=gpu_inventory(), free_disk_bytes=free, python=str(PYTHON), family=family,
                test_opened=False)


def unchanged_files(identity):
    """Fast stat guard complements preflight hashes and immutable mounted inputs."""
    files = [Path(identity["base"]["path"]), Path(identity["arrays"]["path"]),
             Path(identity["config"]["path"]), Path(identity["selection"]["path"])]
    files.extend(Path(e["path"]) for e in identity["worker"]["entries"])
    return {str(p): [p.stat().st_dev, p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns] for p in files}
