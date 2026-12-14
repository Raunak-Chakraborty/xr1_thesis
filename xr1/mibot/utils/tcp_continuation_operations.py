"""Receipt validation, durable evidence, and transfer helpers."""
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

from mibot.utils import tcp_continuation_contract as c

p = c.parent


def fsync_dir(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_publish(tmp, path):
    with tmp.open("rb") as stream:
        os.fsync(stream.fileno())
    os.link(tmp, path)
    tmp.unlink()
    fsync_dir(path.parent)


def stop_marker(run):
    return run.parent / f"{run.name}.STOP_REQUESTED"


def evidence_zip(archive, files):
    archive = Path(archive)
    if archive.exists():
        sidecar = archive.with_name(archive.name + ".sha256")
        if sidecar.exists():
            p.verify_sidecar(archive)
        with zipfile.ZipFile(archive) as saved:
            p.require(saved.testzip() is None and sorted(saved.namelist()) == sorted(files),
                      "Existing evidence archive inventory drift")
            import hashlib
            for name, path in files.items():
                with saved.open(name) as stream:
                    checksum = hashlib.file_digest(stream, "sha256").hexdigest()
                p.require(checksum == p.sha(path), f"Existing evidence archive content drift: {name}")
        if not sidecar.exists():
            p.write_sidecar(archive)
            fsync_dir(archive.parent)
        return
    with tempfile.NamedTemporaryFile(dir=archive.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as bundle:
            for name, path in sorted(files.items()):
                p.require(not Path(name).is_absolute() and ".." not in Path(name).parts
                          and path.suffix not in {".ckpt", ".pt", ".safetensors"}, "Unsafe evidence payload")
                bundle.write(path, name)
        checksum = p.sha(tmp)
        atomic_publish(tmp, archive)
        p.write_sidecar(archive, checksum)
        fsync_dir(archive.parent)
    finally:
        tmp.unlink(missing_ok=True)


def training_environment():
    p.require(os.getenv("HF_HUB_OFFLINE") == os.getenv("TRANSFORMERS_OFFLINE") == "1"
              and os.getenv("MAX_LENGTH") == "12288" and not os.getenv("XR1_DOOSAN_OFFLINE_FRAME_ROOT")
              and Path(os.environ["XR1_DOOSAN_ZIP_CACHE_ROOT"]).resolve(strict=True) == p.CACHE.resolve(strict=True),
              "Training requires the audited offline processor and ZIP cache paths")


def validate_preparation(prepared, *, live=False, all_files=False):
    common = p.read(p.verify_sidecar(prepared / "common.json"))
    p.require(common["schema"] == c.GATE and common["status"] == "FINALIZED"
              and type(common["job_id"]) is int and common["job_id"] > 0
              and common["source_sha256"] == c.verify_source(), "Invalid shared CPU receipt/source")
    files = common["prepared_files"]
    essential = {name: checksum for name, checksum in files.items()
                 if name in {"effective_config.json", "coverage.json", "policy.json", "parent_masters.json", "cpu_gate.json"}
                 or name.endswith("/recipe.json")}
    p.require(len(essential) == 7, "Required CPU evidence missing")
    p.verify_files(prepared, files if all_files else essential)
    gate = p.read(prepared / "cpu_gate.json")
    p.require(gate["status"] == "QUALIFIED" and gate["full_released_model"] and gate["b1_only"]
              and gate["train_only"] and not gate["sealed_test_opened"] and not gate["cuda_parity"]
              and set(gate["runs"]) == c.VARIANTS.keys(), "CPU gate incomplete")
    coverage = p.read(prepared / "coverage.json")
    recipes = {}
    for run_id in c.VARIANTS:
        folder = prepared / run_id
        path = folder / "recipe.json"
        recipe = p.read(path)
        receipt = p.read(p.verify_sidecar(folder / "cpu_receipt.json"))
        p.require(receipt == dict(schema=c.GATE, status="FINALIZED", run_id=run_id, job_id=common["job_id"],
                                  common_sha256=p.sha(prepared / "common.json"), source_sha256=common["source_sha256"],
                                  recipe_sha256=p.sha(path), independent_cpu=True, gpu_parity=False),
                  "Variant CPU receipt mismatch")
        c.validate_recipe(recipe)
        p.require(recipe["run_id"] == run_id and recipe["source_sha256"] == common["source_sha256"]
                  and recipe["config_sha256"] == files["effective_config.json"]
                  and recipe["parent_masters_sha256"] == files["parent_masters.json"]
                  and all(recipe[key] == coverage[key] for key in ("position_sha256", "global_sha256", "scales")),
                  "Shared preparation and variant bindings differ")
        recipes[run_id] = recipe
    a, b = recipes.values()
    p.require(all(a[key] == b[key] for key in ("frequency", "frequency_ratios", "frequency_status")),
              "Frequency calibration must be shared")
    if live:
        p.require(prepared.resolve().parent == c.PREPARATIONS.resolve()
                  and common["runtime_files"][str(p.BASE)] == p.BASE_SHA
                  and common["runtime_files"][str(c.PARENT_CHECKPOINT)] == p.MUON48_SHA
                  and p.file_stamp(p.BASE) == common["base_stamp"]
                  and p.file_stamp(c.PARENT_CHECKPOINT) == common["parent_stamp"], "Runtime assets changed")
        gate_runtime = {str(file): sha for file, sha in common["runtime_files"].items()
                        if file not in {str(p.BASE), str(c.PARENT_CHECKPOINT)}}
        for path, checksum in gate_runtime.items():
            p.require(p.sha(path) == checksum, f"CPU-bound runtime asset changed: {path}")
        cache = p.read(prepared / "train_cache.json")
        for path, row in cache.items():
            archive = Path(path)
            p.require(p.file_stamp(archive) == row["archive_stamp"]
                      and p.sha(archive.with_suffix(".metadata.json")) == row["sidecar_sha256"],
                      f"Training cache changed: {path}")
    return common, recipes


def copy_verified(src, dest, checksum, *, link=False):
    src, dest = Path(src), Path(dest)
    p.require(p.sha(src) == checksum, f"Transfer source checksum mismatch: {src}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        p.require(not dest.is_symlink() and p.sha(dest) == checksum, f"Transfer destination conflict: {dest}")
        return
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        if link:
            tmp.unlink()
            try:
                os.link(src, tmp)
            except OSError:
                shutil.copyfile(src, tmp)
        else:
            shutil.copyfile(src, tmp)
        p.require(p.sha(tmp) == checksum, f"Transfer failed checksum: {dest}")
        atomic_publish(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
