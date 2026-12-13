#!/usr/bin/env python3
"""Persistent dual-GPU VAL476 inference and restartable evidence export."""
import argparse
import fcntl
import hashlib
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mibot.utils import joint_fk_contract as c
from mibot.utils.joint_fk_export import evidence_zip, publish_sidecar
from mibot.utils.joint_fk_gpu import STARTUP_FREE_MIB, shared_gpu, verify_worker_gpu
from tools.evaluate_joint_fk_saved import (
    ARRAYS_SHA, BASELINE_METRICS_SHA, HISTORICAL_SHA, OBSERVATION_SHA, REFERENCE_ARRAYS, compare, verify_model,
)

p = c.parent
ENTRYPOINT = Path(__file__).resolve()
RESULTS = Path("/mnt/robotics_ssd/ktt_rc_robotics_thesis/xr1_offline_evaluation") / c.EXPERIMENT / "results"
PARITY_PROOF = "bitwise_cold_vs_persistent_A_B_A"
PARITY_WINDOWS = np.linspace(0, 475, 6, dtype=int).tolist()


def prepared_transfer(transfer, *, check_checkpoint_files=True):
    manifest = p.read(p.verify_sidecar(transfer / "candidates.json"))
    source = manifest["source_sha256"]
    verified = c.validate_common(transfer / "common.json", source)
    p.require(manifest["schema"] == "xr1-joint-fk-val476-candidates-v1"
              and p.sha(transfer / "common.json") == manifest["common_sha256"], "Wrong continuation transfer manifest")
    recipes = {name: c.validate_receipt(transfer / name / "cpu_receipt.json", name, source, validated_common=verified)[0]
               for name in c.VARIANTS}
    config = p.read(transfer / "effective_config.json")
    p.validate_model_data(config)
    report = p.read(transfer / "policy_inventories.json")[p.PRIMARY]
    entries = manifest["checkpoints"]
    p.require(entries and manifest["expected_val476_predictions"] == 476 * len(entries)
              and len({e["label"] for e in entries}) == len({e["sha256"] for e in entries}) == len(entries),
              "Missing or duplicate new candidates")
    final_receipts = {}
    for e in entries:
        run_id, step = e["run_id"], e["step"]
        p.require(run_id in c.VARIANTS and type(step) is int and 0 < step <= c.STEPS
                  and e["label"] == f"{run_id}-local-{step:06d}"
                  and e["file"] == f"{run_id}/checkpoints/local-{step:06d}.ckpt"
                  and e["receipt_sha256"] == p.sha(transfer / run_id / "cpu_receipt.json"),
                  "Wrong checkpoint namespace or receipt")
        p.require_sha(e["sha256"])
        if run_id not in final_receipts:
            final_receipts[run_id] = p.read(p.verify_sidecar(transfer / run_id / "final_receipt.json"))
        receipt = final_receipts[run_id]
        p.require(receipt["status"] in ("COMPLETE", "GRACEFUL_STOP") and receipt["run_id"] == run_id
                  and receipt["cpu_receipt_sha256"] == e["receipt_sha256"]
                  and all(receipt[key] == value for key, value in c.cursor(receipt["local_step"]).items())
                  and any(row["sha256"] == e["sha256"] and row["local_step"] == step
                          and row["parent_step"] == c.PARENT_STEP + step and row["run_id"] == run_id
                          and row["file"] == e["file"].split("/", 1)[1]
                          and row["recipe_sha256"] == p.digest(recipes[run_id])
                          for row in receipt["candidate_records"]), "Checkpoint absent from validated run receipt")
        if check_checkpoint_files:
            p.verify_files(transfer, {e["file"]: e["sha256"]})
    return recipes, config, report, entries


def binding_for(transfer, recipes, report, optimizer, entry):
    from mibot.utils.joint_fk_checkpoint import binding

    recipe = recipes[entry["run_id"]]
    return binding(recipe, report, recipe["effective_config_sha256"],
                   p.read(transfer / "parent_recipe.json"), optimizer)


def adapter(factory, inventories):
    from mibot.utils.joint_fk_checkpoint import PersistentContinuationRestore

    return PersistentContinuationRestore(factory, "cuda:0", inventories)


def parity_candidates(entries):
    a = entries[0]
    b = next((e for e in entries if e["run_id"] != a["run_id"]), entries[min(1, len(entries) - 1)])
    return [a, b]


def verify_switching(restore, restorer, predict_at, plan, root, observation_identity):
    a, b = plan["parity"]

    def predictions(entry):
        print(f"PARITY_CHECKPOINT {entry['label']}", flush=True)
        model = restore(entry)
        return model, [predict_at(model, i) for i in PARITY_WINDOWS]

    def equal(reference, switched):
        return all(x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
                   for x, y in zip(reference, switched, strict=True))

    cold_a = predictions(a)[1]
    restorer.reset()
    cold_b = predictions(b)[1]
    restorer.reset()
    persistent, hot_a = predictions(a)
    p.require(equal(cold_a, hot_a), "Cold versus persistent A prediction bytes differ")
    for entry, cold in ((b, cold_b), (a, cold_a)):
        model, hot = predictions(entry)
        p.require(model is persistent and equal(cold, hot), f"Persistent prediction parity failed: {entry['label']}")
    path = root / "parity.json"
    p.exclusive_json(path, dict(gpu=plan["gpu"], gpu_uuid=plan["gpu_uuid"], exact=True,
                               checkpoint_a=a["sha256"], checkpoint_b=b["sha256"], windows=PARITY_WINDOWS,
                               verification=PARITY_PROOF, selected_masters_verified=True,
                               output_sha256={key: [hashlib.sha256(v.tobytes()).hexdigest() for v in values]
                                              for key, values in (("A", cold_a), ("B", cold_b))},
                               observation_identity=observation_identity, campaign_sha256=plan["campaign_sha256"]))
    publish_sidecar(path)
    print(f"PREDICTION_PARITY=PASS windows={PARITY_WINDOWS}", flush=True)


def reference_driver():
    directory = p.KIT
    sys.path.insert(0, str(directory))
    import evaluate_joint_expanded
    return evaluate_joint_expanded


def campaign_for(transfer, manifest, historical, baseline, expanded, expanded_sha,
                 *, reference_arrays=REFERENCE_ARRAYS):
    p.require(p.sha(historical) == HISTORICAL_SHA and p.sha(reference_arrays) == ARRAYS_SHA,
              "Saved historical joint or Muon48 reference bytes differ")
    p.verify_files(baseline, {"selection476.json": p.SELECTION_SHA, "muon48_metrics.json": BASELINE_METRICS_SHA})
    p.require((expanded is None) == (expanded_sha is None), "Supply saved expanded TCP and its SHA256 together")
    if expanded is not None:
        p.require(p.sha(expanded) == p.require_sha(expanded_sha), "Expanded TCP saved result checksum drift")
    return dict(schema="xr1-joint-fk-val476-campaign-v1", stage="val476", source_sha256=manifest["source_sha256"],
                common_sha256=manifest["common_sha256"], candidates_sha256=p.sha(transfer / "candidates.json"),
                calibration_sha256=p.sha(transfer / "calibration.json"),
                qualification_sha256=p.sha(transfer / "measured_fk_qualification.json"),
                recipes={key: p.sha(transfer / key / "recipe.json") for key in c.VARIANTS},
                historical_joint_sha256=HISTORICAL_SHA, muon48_reference_sha256=ARRAYS_SHA,
                muon48_metrics_sha256=BASELINE_METRICS_SHA, expanded_tcp_sha256=expanded_sha,
                selection_sha256=p.SELECTION_SHA, observation_identity=OBSERVATION_SHA)


def result_binding(entry, campaign):
    return dict(campaign_sha256=p.digest(campaign), source_sha256=campaign["source_sha256"],
                calibration_sha256=campaign["calibration_sha256"], qualification_sha256=campaign["qualification_sha256"],
                recipe_sha256=campaign["recipes"][entry["run_id"]], candidate=entry)


def verify_result(root, entry, campaign, windows, *, frozen_identity=None, decode=False):
    files = {f.name for f in root.iterdir() if f.is_file() and not f.is_symlink()
             and not (f.name.startswith("audit.json.sha256.") and f.suffix == ".pending")}
    p.require(files == {"audit.json", "audit.json.sha256", "metrics.json",
                        *(f"window_{i:03d}.npz" for i in range(1, len(windows) + 1))},
              f"Completed checkpoint file inventory differs: {root}")
    result = verify_model(lambda f: (root / f).read_bytes(), windows, frozen_identity, decode=decode)
    audit = result[-1]
    p.require(audit["new_checkpoint_sha256"] == entry["sha256"]
              and audit["observation_identity"] == campaign["observation_identity"]
              and audit["continuation"] == result_binding(entry, campaign), f"Completed checkpoint identity differs: {root}")
    return result


def verify_plan(plan_path, plan, entries, transfer):
    worker = plan_path.parent
    attempt = worker.parent
    out = attempt.parent.parent
    p.require(out.parent == RESULTS.resolve() and attempt.parent.name == "attempts"
              and worker.name == f"gpu-{plan['gpu']}" and plan["attempt"] == attempt.name,
              "Use a plan issued by the isolated continuation supervisor")
    campaign = p.read(p.verify_sidecar(out / "campaign.json"))
    p.require(plan["campaign_sha256"] == p.digest(campaign)
              and campaign["candidates_sha256"] == p.sha(transfer / "candidates.json")
              and plan["parity"] == parity_candidates(entries)
              and plan["entries"] and all(entry in entries for entry in plan["entries"]), "Worker plan identity differs")
    return campaign


def verify_worker_evidence(out, audit, entry, campaign, parity_entries):
    attempt, gpu = audit["attempt"], audit["gpu"]
    p.require(isinstance(attempt, str) and Path(attempt).name == attempt and attempt.startswith("attempt-")
              and type(gpu) is int and gpu >= 0, "Invalid worker evidence location")
    root = out / "attempts" / attempt / f"gpu-{gpu}"
    plan = p.read(p.verify_sidecar(root / "plan.json"))
    parity_path = p.verify_sidecar(root / "parity.json")
    parity = p.read(parity_path)
    output_hashes = parity.pop("output_sha256")
    p.require(set(output_hashes) == {"A", "B"} and all(len(values) == len(PARITY_WINDOWS)
              for values in output_hashes.values()), "Missing parity output digests")
    for values in output_hashes.values():
        for digest in values:
            p.require_sha(digest)
    p.require(plan["attempt"] == attempt and plan["gpu"] == gpu and plan["gpu_uuid"] == audit["gpu_uuid"]
              and plan["campaign_sha256"] == p.digest(campaign) and entry in plan["entries"]
              and plan["parity"] == parity_entries and p.sha(parity_path) == audit["parity_sha256"]
              and parity == dict(gpu=gpu, gpu_uuid=audit["gpu_uuid"], exact=True,
                                 checkpoint_a=parity_entries[0]["sha256"], checkpoint_b=parity_entries[1]["sha256"],
                                 windows=PARITY_WINDOWS, verification=PARITY_PROOF, selected_masters_verified=True,
                                 observation_identity=campaign["observation_identity"], campaign_sha256=p.digest(campaign)),
              "Missing or mismatched worker prediction parity evidence")


def collect_results(out, entries, campaign, windows):
    completed = {}
    parity_entries = parity_candidates(entries)
    for entry in entries:
        label = entry["label"]
        dest = out / "checkpoints" / label
        if dest.exists():
            paths = [dest]
        else:
            paths = [path for path in out.glob(f"attempts/attempt-*/gpu-*/{label}")
                     if (path / "audit.json.sha256").is_file()]
        p.require(len(paths) <= 1, f"Multiple audited copies of {label}")
        for path in paths:
            _, _, _, audit = verify_result(path, entry, campaign, windows)
            verify_worker_evidence(out, audit, entry, campaign, parity_entries)
            if path != dest:
                p.require(path.parent.relative_to(out).as_posix() == f"attempts/{audit['attempt']}/gpu-{audit['gpu']}",
                          "Audit worker location differs")
                # The campaign lock covers collection and atomic publication.
                path.rename(dest)
            completed[label] = audit
    return completed


def tee_worker(stream, path, prefix):
    with stream, path.open("x", buffering=1) as log:
        for line in stream:
            log.write(line)
            print(f"[{prefix}] {line.rstrip()}", flush=True)
        os.fsync(log.fileno())


def supervise_workers(jobs, lock_fd):
    children = []
    interrupted = False

    def request_stop(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    previous_handler = signal.signal(signal.SIGINT, request_stop)
    try:
        with ThreadPoolExecutor(max_workers=len(jobs)) as threads:
            try:
                for argv, env, root in jobs:
                    if interrupted:
                        raise KeyboardInterrupt
                    proc = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                            text=True, errors="replace", bufsize=1, start_new_session=True,
                                            pass_fds=(lock_fd,))
                    children.append((proc, threads.submit(tee_worker, proc.stdout, root / "worker.log", root.name)))
                while True:
                    if interrupted:
                        raise KeyboardInterrupt
                    status = [proc.poll() for proc, _ in children]
                    for _, stream in children:
                        if stream.done():
                            stream.result()
                    p.require(all(code in (None, 0) for code in status),
                              f"Persistent evaluation worker failed: {status}")
                    if all(code == 0 for code in status):
                        break
                    time.sleep(.15)
                for _, stream in children:
                    stream.result()
            finally:
                # The workers have separate sessions. Signal only our direct children.
                for proc, _ in children:
                    if proc.poll() is None:
                        proc.terminate()
                for proc, _ in children:
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
    finally:
        signal.signal(signal.SIGINT, previous_handler)


def run_pending(reference, transfer, out, gpu_ids, pending, entries, campaign, startup_free, lock_fd):
    p.require(len(set(gpu_ids)) == 2, "Select two distinct physical RTX A5000 GPU indices")
    active = gpu_ids[:min(len(pending), 2)]
    devices = [shared_gpu(gpu, min_free=startup_free, log_processes=True) for gpu in active]
    p.require(len({d["uuid"] for d in devices}) == len(active), "Workers would use the same physical GPU")
    attempt = Path(mkdtemp(prefix="attempt-", dir=out / "attempts"))
    jobs = []
    for i, (gpu, device) in enumerate(zip(active, devices, strict=True)):
        root = attempt / f"gpu-{gpu}"
        root.mkdir()
        plan = dict(gpu=gpu, gpu_uuid=device["uuid"], startup_free_mib=startup_free,
                    attempt=attempt.name, campaign_sha256=p.digest(campaign),
                    entries=pending[i::len(active)], parity=parity_candidates(entries))
        file = root / "plan.json"
        p.exclusive_json(file, plan)
        publish_sidecar(file)
        for e in {row["label"]: row for row in plan["entries"] + plan["parity"]}.values():
            (root / f"{e['label']}.checkpoint.sha256").write_text(f"{e['sha256']}  {Path(e['file']).name}\n")
        jobs.append(([sys.executable, "-B", str(ENTRYPOINT), "worker", str(transfer), "val476", str(file)],
                     reference.worker_env(device["uuid"]), root))
    started = time.monotonic()
    try:
        supervise_workers(jobs, lock_fd)
    finally:
        print(f"EVALUATION_ATTEMPT {attempt.name} elapsed={time.monotonic() - started:.1f}s logs={attempt}", flush=True)


def publish_finalization(out, campaign, completed, compare_results):
    final = out / "final"
    audits = {key: p.sha(out / "checkpoints" / key / "audit.json") for key in completed}
    if not final.exists():
        pending = Path(mkdtemp(prefix="finalize-", dir=out))
        try:
            compare_results(pending / "paired_measured_cartesian.json")
            outputs = {path.name: p.sha(path) for path in pending.iterdir()}
            p.exclusive_json(pending / "evaluation_receipt.json", dict(
                schema="xr1-joint-fk-val476-eval-receipt-v1", stage="val476", campaign_sha256=p.digest(campaign),
                candidates=len(audits), predictions=sum(row["windows"] for row in completed.values()),
                parity=PARITY_PROOF, historical_checkpoint_runs=0, sealed_test_opened=False,
                observation_identity=campaign["observation_identity"], audits=audits, files=outputs))
            publish_sidecar(pending / "evaluation_receipt.json")
            pending.rename(final)
        except Exception as exc:
            p.exclusive_json(pending / "failure.json", dict(type=type(exc).__name__, error=str(exc)))
            raise
    receipt = p.read(p.verify_sidecar(final / "evaluation_receipt.json"))
    p.require(receipt["campaign_sha256"] == p.digest(campaign) and receipt["audits"] == audits,
              "Saved finalization names different inputs")
    p.require(set(receipt["files"]) == {"paired_measured_cartesian.json", "paired_measured_cartesian.json.sha256",
                                      "paired_measured_cartesian-windows.jsonl",
                                      "paired_measured_cartesian-windows.jsonl.sha256"},
              "Missing paired analysis outputs")
    p.verify_files(final, receipt["files"])


def export_evaluation(out, transfer):
    files = {f"results/{f.relative_to(out)}": f for f in out.rglob("*")
             if f.is_file() and f.name != ".campaign.lock" and
             not (f.relative_to(out).parts[0] == "attempts" and f.suffix == ".npz")}
    for name in ("common.json", "common.json.sha256", "candidates.json", "candidates.json.sha256",
                 "calibration.json", "measured_fk_qualification.json", "coverage.json", "fk_scales.json"):
        files[f"provenance/{name}"] = transfer / name
    for run_id in c.VARIANTS:
        for name in ("recipe.json", "cpu_receipt.json", "cpu_receipt.json.sha256", "final_receipt.json",
                     "final_receipt.json.sha256"):
            if (transfer / run_id / name).is_file():
                files[f"provenance/{run_id}/{name}"] = transfer / run_id / name
    for name in ("SOURCE.child.sha256", "SOURCE.sha256"):
        files[f"provenance/{name}"] = c.ROOT / name
    evidence = out.with_name(out.name + "-evaluation-evidence.zip")
    evidence_zip(evidence, files, recover=True)
    print(f"EVALUATION_EVIDENCE={evidence}", flush=True)


def run_campaign(args, transfer, reference):
    started = time.monotonic()
    out = args.output.resolve()
    p.require(out.parent == RESULTS.resolve(), "Use a dedicated continuation results directory")
    _, _, _, entries = prepared_transfer(transfer, check_checkpoint_files=False)
    manifest = p.read(p.verify_sidecar(transfer / "candidates.json"))
    p.require(manifest["checkpoints"] == entries, "Candidate manifest changed during setup")
    args_common = (args.historical_joint_results, args.baseline, args.expanded_tcp_windows, args.expanded_tcp_sha256)
    campaign = campaign_for(transfer, manifest, *args_common)
    windows = reference.selection("val476")["windows"]
    out.mkdir(exist_ok=True)
    with (out / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = out / "campaign.json"
        if path.exists():
            p.require(p.read(path) == campaign, "Result directory belongs to a different campaign")
        else:
            p.require(set(out.iterdir()) == {out / ".campaign.lock"}, "Result directory contains unrelated data")
            p.exclusive_json(path, campaign)
        if not path.with_suffix(".json.sha256").exists():
            publish_sidecar(path)
        p.verify_sidecar(path)
        for name in ("checkpoints", "attempts"):
            (out / name).mkdir(exist_ok=True)
        completed = collect_results(out, entries, campaign, windows)
        pending = [entry for entry in entries if entry["label"] not in completed]
        print(f"VAL476 checkpoints verified={len(completed)} pending={len(pending)}", flush=True)
        if pending:
            p.require(args.command == "run", "CPU-only finalization requires all candidate audits; rerun the GPU command")
            reference.preflight(transfer, "val476", protocol=sys.modules[__name__], check_checkpoint_files=False)
            p.require(p.sha(transfer / "candidates.json") == campaign["candidates_sha256"],
                      "Candidate manifest changed after preflight")
            run_pending(reference, transfer, out, args.gpus, pending, entries, campaign, args.startup_free_mib,
                        lock.fileno())
            completed = collect_results(out, entries, campaign, windows)
        p.require(len(completed) == len(entries), "Some checkpoint evaluations have no qualified audit")

        def compare_results(output):
            compare(out, args.historical_joint_results, args.baseline, reference.VAL, transfer, output,
                    args.expanded_tcp_windows, args.expanded_tcp_sha256)

        publish_finalization(out, campaign, completed, compare_results)
        export_evaluation(out, transfer)
    by_gpu = {}
    for audit in completed.values():
        maxima = by_gpu.setdefault(audit["gpu_uuid"], [0, 0])
        maxima[0] = max(maxima[0], audit["peak_allocated"])
        maxima[1] = max(maxima[1], audit["peak_reserved"])
    for gpu, (allocated, reserved) in by_gpu.items():
        print(f"VRAM {gpu} peak_allocated={allocated / 2**20:.0f} MiB peak_reserved={reserved / 2**20:.0f} MiB")
    print(f"VAL476_DONE candidates={len(completed)} predictions={sum(a['windows'] for a in completed.values())} "
          f"elapsed={time.monotonic() - started:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run", "worker", "finalize"):
        cli = sub.add_parser(name)
        cli.add_argument("transfer", type=Path)
        cli.add_argument("stage", choices=["val476"])
        if name in ("run", "finalize"):
            cli.add_argument("output", type=Path)
            cli.add_argument("--historical-joint-results", type=Path, required=True)
            cli.add_argument("--baseline", type=Path, required=True)
            cli.add_argument("--expanded-tcp-windows", type=Path)
            cli.add_argument("--expanded-tcp-sha256")
        if name == "run":
            cli.add_argument("--gpus", type=int, nargs=2, required=True)
            cli.add_argument("--startup-free-mib", type=int, default=STARTUP_FREE_MIB)
        if name == "worker":
            cli.add_argument("plan", type=Path)
    args = parser.parse_args()
    protocol = sys.modules[__name__]
    reference = reference_driver()
    transfer = args.transfer.resolve(strict=True)
    try:
        if args.command == "prepare":
            reference.preflight(transfer, args.stage, protocol=protocol)
        elif args.command == "worker":
            reference.worker(transfer, args.stage, args.plan, protocol=protocol)
        else:
            if args.command == "run":
                p.require(args.startup_free_mib > 0, "Startup VRAM threshold must be positive")
            run_campaign(args, transfer, reference)
    except KeyboardInterrupt:
        print("VAL476 interrupted. Completed audits and partial attempts are preserved.", file=sys.stderr, flush=True)
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
