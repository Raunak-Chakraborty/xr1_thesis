"""Resumable dual-A5000 foreground execution, derived from the verified persistent runners."""
from collections import defaultdict
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

from artifacts import HERE, atomic, bind, digest, read, require, sha, verify, write
from interventions import NULL, conditions
from workstation import environment, gpu_guard, processor_identity, runtime_versions, source, unchanged_files


def prediction_count(unit):
    if unit["kind"] == "val476":
        return len(unit["rows"])
    return sum(len(p["seeds"]) * len(conditions(p["kind"])) for p in unit["pairs"])


def plan_work(entries, pairs, pair_mode, val_count, family, suite="both"):
    result = []
    for i, entry in enumerate(entries):
        if family == "native" and suite in ("val476", "both"):
            for j in range(0, val_count, 32):
                gpu = i % 2 if len(entries) > 1 else (j // 32) % 2
                result.append(dict(id=f"{entry['label']}-v{j:03d}", gpu=gpu, entry=entry,
                                   kind="val476", rows=list(range(j, min(j + 32, val_count)))))
        if suite in ("natural", "both") and (
                pair_mode == "all" or (pair_mode == "final" and i == len(entries) - 1)):
            for j in range(0, len(pairs), 2):
                result.append(dict(id=f"{entry['label']}-p{j:04d}", gpu=(j // 2) % 2, entry=entry,
                                   kind="natural", pairs=pairs[j:j + 2]))
    require(result, "No evaluation units; inspect natural match/control support and campaign options")
    return result


def keys(unit):
    if unit["kind"] == "val476":
        return [[i] for i in unit["rows"]]
    result = []
    for pair in unit["pairs"]:
        result.extend([pair["id"], seed, name] for seed in pair["seeds"] for name in conditions(pair["kind"]))
    return result


def shard_identity(plan_id, unit):
    return dict(plan_sha256=plan_id, unit_sha256=digest(unit), keys_sha256=digest(keys(unit)),
                predictions=prediction_count(unit), gpu=unit["gpu"], checkpoint=unit["entry"]["sha256"])


def complete(root, plan_id, unit):
    target = root / "shards" / unit["id"]
    marker = target / "complete.json"
    if not marker.exists():
        require(not target.exists(), f"Unexpected unpublished shard directory: {target}")
        return False
    receipt = read(marker)
    require(receipt["identity"] == shard_identity(plan_id, unit), f"Completed shard identity drift: {target}")
    verify(target / "predictions.npz", receipt["predictions_sha256"])
    return True


def publish(root, plan_id, unit, normal, physical, hashes, elapsed):
    dest = root / "shards" / unit["id"]
    dest.parent.mkdir(exist_ok=True)
    attempt = Path(tempfile.mkdtemp(dir=dest.parent, prefix=f".incomplete-{unit['id']}-"))
    path = attempt / "predictions.npz"
    with atomic(path, exclusive=True) as stream:
        np.savez_compressed(stream, normalized=np.stack(normal), base_increments=np.stack(physical),
                            input_token_pixel_all_sha256=np.asarray(hashes), keys_sha256=digest(keys(unit)))
    write(attempt / "complete.json", dict(identity=shard_identity(plan_id, unit), predictions_sha256=sha(path),
                                          seconds=elapsed, predictions_per_second=len(normal) / max(elapsed, 1e-6)),
          exclusive=True)
    require(not dest.exists(), f"Shard already published: {dest}")
    attempt.rename(dest)
    fd = os.open(dest.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read_shard(root, plan_id, unit):
    require(complete(root, plan_id, unit), f"Missing completed shard {unit['id']}")
    with np.load(root / "shards" / unit["id"] / "predictions.npz", allow_pickle=False) as data:
        count = prediction_count(unit)
        require(data["keys_sha256"].item() == digest(keys(unit)) and data["normalized"].shape == (count, 30, 60)
                and data["base_increments"].shape == (count, 30, 6)
                and data["input_token_pixel_all_sha256"].shape == (count, 3)
                and np.isfinite(data["normalized"]).all() and np.isfinite(data["base_increments"]).all(),
                f"Completed shard arrays invalid: {unit['id']}")
        return data["normalized"], data["base_increments"]


def child_args(mode, request, *args):
    return [sys.executable, "-B", "-u", str(HERE / "evaluate.py"), mode, str(request), *map(str, args)]


def foreground(commands):
    """Stream two foreground children. Terminate our sibling on any failure."""
    children, logs, threads = [], [], []

    def tee(proc, path, label):
        with path.open("x", encoding="utf-8", buffering=1) as log:
            for line in proc.stdout:
                log.write(line)
                print(f"[{label}] {line}", end="", flush=True)

    try:
        for command, env, log, label in commands:
            proc = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, errors="replace", start_new_session=True)
            children.append(proc)
            watcher = threading.Thread(target=tee, args=(proc, log, label), daemon=True)
            watcher.start()
            threads.append(watcher)
            logs.append(log)
        while True:
            status = [p.poll() for p in children]
            if any(code not in (0, None) for code in status):
                raise RuntimeError(f"Foreground worker failed: {status}; logs: {logs}")
            if all(code == 0 for code in status):
                break
            time.sleep(.15)
    finally:
        for p in children:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for p in children:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
        for watcher in threads:
            watcher.join(timeout=10)
        for proc in children:
            proc.stdout.close()


def log_commands(mode, request, root, job, attempt, indices):
    return [(child_args(mode, request, gpu), environment(job["source"], job["gpu"]["uuids"][str(gpu)]),
             root / f"{mode.lstrip('_')}-gpu{gpu}-{attempt}.log", f"GPU {gpu}") for gpu in indices]


def check_job(job):
    require(source(job["source"]["root"], job["family"]) == job["source"], "Preflight source changed")
    require(unchanged_files(job) == job["bound_files"], "Preflight asset inode/size/mtime changed")
    require(runtime_versions() == job["versions"], "Workstation Python packages changed since preflight")
    for entry in job["worker"]["entries"]:
        if "contract_path" in entry:
            verify(entry["contract_path"], entry["contract_sha256"])


def verify_clean(inputs, job, i):
    refs = inputs_reference()
    w = job["windows"][i]
    batch, hashes = inputs.clean(w)
    require(hashes == (refs[i]["input_token_sha256"], refs[i]["input_pixel_sha256"]),
            f"Historical token/pixel identity differs at row {i}")
    return w, batch, hashes


def inputs_reference():
    # Loaded by the worker once even when several checkpoints reuse the same observations.
    if not hasattr(inputs_reference, "rows"):
        inputs_reference.rows = read(HERE / "reference/val476_inputs.json")
    return inputs_reference.rows


def parity_worker(request, gpu):
    from models import Inputs, Persistent, configure

    packet = read(request)
    job, out = packet["job"], Path(packet["out"])
    check_job(job)
    gpu_guard(gpu, worker=True)
    configure(job["family"])
    require(processor_identity() == job["worker"]["processor"], "Workstation processor identity changed")
    inputs = Inputs(job)
    model = Persistent(job)
    indices = job["parity_rows"]
    fixed = [verify_clean(inputs, job, i) for i in indices]
    entries = job["worker"]["entries"]
    a, b = entries[0], entries[-1]
    track = []

    def predictions(entry, tag, *, audit=False):
        start = time.monotonic()
        model.restore(entry)
        frozen = model.verify_frozen() if audit else None
        before = model.versions()
        values = np.stack([model.predict(batch, w["seed"]) for w, batch, _ in fixed])
        require(before == model.versions(), "Parameter or buffer mutated during parity")
        track.append(dict(activation=tag, step=entry["step"], seconds=time.monotonic() - start,
                          frozen_tensors_verified=frozen, predictions=len(values)))
        return values

    cold_a = predictions(a, "cold A", audit=True)
    model.reset()
    if a == b:
        cold_b = predictions(a, "independent cold A", audit=True)
        require(np.array_equal(cold_a, cold_b), "Independent cold loads differ on the same GPU")
        sequence = [(a, cold_a, "persistent A reload"), (a, cold_a, "persistent A repeated reload")]
    else:
        cold_b = predictions(b, "cold B", audit=True)
        sequence = [(a, cold_a, "persistent A"), (b, cold_b, "persistent B"), (a, cold_a, "persistent A restored")]
    for entry, expect, tag in sequence:
        values = predictions(entry, tag)
        require(np.array_equal(values, expect), f"Cold/persistent parity failed on GPU {gpu}: {tag}")
    final_frozen = model.verify_frozen()
    physical = np.stack([[inputs.decode(v, w) for v, (w, _, _) in zip(row, fixed, strict=True)]
                         for row in (cold_a, cold_b)])
    archive_distance = None
    if job["family"] == "muon48":
        from historical import legacy_config, reference
        data = legacy_config(job["config"]["path"])["data"]["params"]["train_datasets"]
        archived = next(reference(Path(job["arrays"]["path"]), data))
        archive_distance = dict(exact=bool(np.array_equal(cold_a, archived.norm[indices])),
                                normalized_source=archived.provenance["normalized_source"],
                                normalized_max_abs=float(np.max(np.abs(cold_a - archived.norm[indices]))),
                                physical_max_abs=float(np.max(np.abs(physical[0] - archived.pred[indices, :, :6]))))
        require(archive_distance["exact"] or (isinstance(archive_distance["normalized_source"], str)
                                             and archive_distance["physical_max_abs"] == 0.),
                f"Frozen archived Muon48 prediction parity failed: {archive_distance}")
    path = out / f"parity-gpu{gpu}.npz"
    with atomic(path) as stream:
        np.savez_compressed(stream, normalized=np.stack((cold_a, cold_b)), increments=physical)
    write(out / f"parity-gpu{gpu}.json",
          dict(identity=packet["identity"], predictions_sha256=sha(path), exact=True, frozen=final_frozen,
               uuid=job["gpu"]["uuids"][str(gpu)], rows=indices, checks=track, archived=archive_distance))
    print(f"GPU {gpu} exact parity passed on {len(indices)} fixed windows", flush=True)


def parity_receipt(root, job, job_sha):
    identity = digest(dict(preflight=job_sha, evaluator=job["evaluator"], gpu=job["gpu"]["uuids"]))
    receipts = [read(root / f"parity-gpu{i}.json") for i in range(2)]
    arrays, decoded = [], []
    for gpu, receipt in enumerate(receipts):
        require(receipt["exact"] is True and receipt["identity"] == identity and receipt["rows"] == job["parity_rows"]
                and receipt["uuid"] == job["gpu"]["uuids"][str(gpu)], f"Invalid parity receipt GPU {gpu}")
        path = root / f"parity-gpu{gpu}.npz"
        verify(path, receipt["predictions_sha256"])
        with np.load(path, allow_pickle=False) as z:
            require(z["normalized"].shape == (2, len(job["parity_rows"]), 30, 60)
                    and z["increments"].shape == (2, len(job["parity_rows"]), 30, 6)
                    and np.isfinite(z["normalized"]).all() and np.isfinite(z["increments"]).all(),
                    "Invalid physical or normalized parity arrays")
            arrays.append(z["normalized"])
            decoded.append(z["increments"])
    cross = dict(exact=bool(np.array_equal(*arrays) and np.array_equal(*decoded)),
                 exact_normalized=bool(np.array_equal(*arrays)), exact_physical=bool(np.array_equal(*decoded)),
                 normalized_max_abs=float(np.max(np.abs(arrays[0] - arrays[1]))),
                 translation_step_max_abs_m=float(np.max(np.abs(decoded[0][..., :3] - decoded[1][..., :3]))),
                 rotvec_step_max_abs_rad=float(np.max(np.abs(decoded[0][..., 3:] - decoded[1][..., 3:]))))
    return dict(identity=identity, preflight_sha256=job_sha, cross_device=cross, within_device=receipts,
                passed=cross["exact"])


def inference_worker(request, gpu):
    import torch

    from models import Inputs, Persistent, configure, interventions

    packet = read(request)
    job, out, plan = packet["job"], Path(packet["out"]), packet["plan"]
    plan_id = digest(plan)
    check_job(job)
    units = [u for u in plan["units"] if u["gpu"] == gpu and not complete(out, plan_id, u)]
    if not units:
        return
    gpu_guard(gpu, worker=True)
    configure(job["family"])
    require(processor_identity() == job["worker"]["processor"], "Workstation processor identity changed")
    inputs, model = Inputs(job), Persistent(job)
    start = time.monotonic()
    count = 0
    total = sum(map(prediction_count, units))
    current = None
    checkpoint_start = start
    checkpoint_count = 0

    def progress(force=False):
        wall = max(time.monotonic() - start, 1e-6)
        rate = count / wall
        if force or count % 16 == 0:
            print(f"{current['label']} {count}/{total} pending done  {rate:.2f} pred/s  "
                  f"ETA {(total-count)/max(rate,1e-6):.0f}s  allocated {torch.cuda.memory_allocated()/2**30:.2f} GiB"
                  f"  reserved {torch.cuda.memory_reserved()/2**30:.2f} GiB", flush=True)

    def benchmark():
        elapsed = time.monotonic() - checkpoint_start
        print(f"CHECKPOINT_BENCHMARK {current['label']} GPU {gpu} calls={checkpoint_count} "
              f"seconds={elapsed:.3f} pred_s={checkpoint_count/max(elapsed, 1e-6):.3f} "
              f"peak_allocated={torch.cuda.max_memory_allocated()} peak_reserved={torch.cuda.max_memory_reserved()}",
              flush=True)

    for unit in units:
        gpu_guard(gpu, worker=True, min_free=0)
        if current != unit["entry"]:
            if current is not None:
                benchmark()
            current = unit["entry"]
            checkpoint_start = time.monotonic()
            checkpoint_count = 0
            torch.cuda.reset_peak_memory_stats()
            print(f"RESTORE {current['label']} starting; {count}/{total} pending done", flush=True)
            first_model = model.wrapper is None
            model.restore(current)
            if first_model:
                frozen_count = model.verify_frozen()
                print(f"Released frozen tensors verified: {frozen_count}", flush=True)
            print(f"RESTORE {current['label']} seconds={time.monotonic()-checkpoint_start:.3f}", flush=True)
        versions = model.versions()
        normal, physical, hashes = [], [], []
        unit_start = time.monotonic()

        def run(batch, w, seed, identity):
            nonlocal count, checkpoint_count
            pred = model.predict(batch, seed)
            normal.append(pred)
            physical.append(inputs.decode(pred, w))
            hashes.append(identity)
            count += 1
            checkpoint_count += 1
            progress()
            return pred

        if unit["kind"] == "val476":
            for i in unit["rows"]:
                w, batch, identity = verify_clean(inputs, job, i)
                run(batch, w, w["seed"], (*identity, inputs.binding(batch)))
        else:
            for pair in unit["pairs"]:
                batches = interventions(inputs, pair)
                identities = {name: (*inputs.hashes(batch), inputs.binding(batch)) for name, batch in batches.items()}
                require(list(batches) == [k[2] for k in keys(unit) if k[0] == pair["id"] and k[1] == pair["seeds"][0]],
                        "Intervention condition order differs")
                for seed in pair["seeds"]:
                    checks = {}
                    for condition, batch in batches.items():
                        w = pair["a" if condition.startswith("A") else "b"]
                        checks[condition] = run(batch, w, seed, identities[condition])
                    require(np.array_equal(checks["AA"], checks[NULL]), "Identical intervention control changed")
        require(versions == model.versions(), "Parameter or buffer mutated during inference")
        publish(out, plan_id, unit, normal, physical, hashes, time.monotonic() - unit_start)
        progress(force=True)
    benchmark()
