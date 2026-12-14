#!/usr/bin/env python3
"""Foreground offline VAL476 campaign, checkpoint-level recovery and CPU finalization."""
import argparse
import csv
import io
import fcntl
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mibot.utils import tcp_continuation_contract as c
from mibot.utils.tcp_continuation_device import gpu_guard_shared
from mibot.utils.tcp_continuation_metrics import GATES, select, summarize, window_metrics
from mibot.utils.tcp_continuation_operations import evidence_zip, validate_preparation

p = c.parent
SSD = Path("/mnt/robotics_ssd/ktt_rc_robotics_thesis")
HF = SSD / "xr1_inference_workspace_v1/hf_cache"
SUITE = "val476"


def historical_evaluator():
    path = p.KIT / "evaluate_tcp_expanded.py"
    spec = importlib.util.spec_from_file_location("verified_tcp_input_evaluator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def namespace_check():
    root = (p.SOURCE_ROOT / "xr1/mibot").resolve()
    for name, module in tuple(sys.modules.items()):
        if name != "mibot" and not name.startswith("mibot."):
            continue
        paths = list(getattr(module, "__path__", ()))
        if getattr(module, "__file__", None):
            paths.append(module.__file__)
        p.require(all(Path(path).resolve().is_relative_to(root) for path in paths),
                  f"Historical namespace shadowing: {name} {paths}")


def transfer_info(transfer, *, check_weights=False):
    common, recipes = validate_preparation(transfer)
    index = p.read(p.verify_sidecar(transfer / "candidates.json"))
    entries = index["checkpoints"]
    p.require(index["schema"] == c.SCHEMA and index["source_sha256"] == common["source_sha256"]
              and index["every"] in (2000, 4000) and len(entries) <= 16
              and len({row["label"] for row in entries}) == len(entries), "Transfer inventory identity differs")
    expected = {}
    for entry in entries:
        run_id = entry["run_id"]
        step = entry["step"]
        label = f"local-{step:06d}"
        p.require(run_id in c.VARIANTS and type(step) is int and index["every"] <= step <= c.STEPS
                  and step % index["every"] == 0 and entry["label"] == f"{run_id}-{label}"
                  and entry["file"] == f"checkpoints/{run_id}/{label}.ckpt" and not entry["graceful"]
                  and entry["recipe_sha256"] == p.digest(recipes[run_id]), "Unrecognized candidate identity")
        expected[entry["file"]] = entry["sha256"]
    manifest = transfer / "CHECKPOINTS.sha256"
    p.require(p.manifest(manifest) == expected, "Checkpoint inventory mismatch")
    if check_weights:
        p.verify_files(transfer, expected)
    return common, recipes, index


def preflight(transfer):
    p.require(os.getenv("CUDA_VISIBLE_DEVICES") == "", "Import preflight must hide CUDA")
    common, recipes, index = transfer_info(transfer, check_weights=True)
    ref = historical_evaluator()
    p.require(SSD.parent.is_mount() and ref.VAL.is_dir() and HF.is_dir() and ref.REF_PROCESSOR.is_dir(),
              "Required workstation VAL476 assets unavailable")
    p.verify_files(p.KIT / "reference", p.manifest(p.KIT / "reference/SHA256SUMS"))
    p.require(p.sha(ref.REFERENCE_ARRAYS) == ref.ARRAYS_SHA
              and p.sha(ref.reference.BASE) == p.BASE_SHA, "Original baseline archive or base bytes differ")
    archived = p.read(p.KIT / "reference/evaluator/local_preflight.json")
    p.verify_files(ref.VAL, archived["validation_json_sha256"])
    p.require({path.relative_to(ref.VAL).as_posix() for path in ref.VAL.rglob("*.json")}
              == set(archived["validation_json_sha256"]), "VAL476 JSON inventory differs")
    p.require(p.sha(ref.reference.LEGACY) == archived["legacy_config_sha256"]
              and p.sha(ref.reference.REF) == archived["reference_config_sha256"], "Historical evaluator configs changed")
    config = p.read(transfer / "effective_config.json")
    new_model = config["model"]["params"]["model"]
    legacy_model = p.read(ref.reference.LEGACY)["model"]["params"]["model"]
    ignored = {"async_train", "motion_focus_loss"}
    p.require(new_model["async_train"] is False
              and {k: v for k, v in new_model.items() if k not in ignored}
              == {k: v for k, v in legacy_model.items() if k not in ignored}, "Inference semantics or architecture drift")
    p.normalizations(config["data"]["params"]["train_datasets"])
    import torch
    from mibot.data.datasets.doosan_json_dataset import DoosanValidationDataset
    from mibot.models.VLA.XR1 import xr1
    from mibot.utils.tcp_continuation_checkpoint import validate_checkpoint

    p.require(not torch.cuda.is_available() and DoosanValidationDataset and xr1 and validate_checkpoint,
              "CUDA-hidden framework imports failed")
    processor = {name: p.sha(path) for name, path in p.processor_file_paths(HF).items()}
    p.require(all(recipe["processor_files_sha256"]["config.json"] == processor["config.json"]
                  for recipe in recipes.values()), "Workstation Qwen architecture differs from CLAIX")
    namespace_check()
    return dict(schema=c.SCHEMA, source_sha256=common["source_sha256"], candidates_sha256=p.sha(transfer / "candidates.json"),
                candidates=len(index["checkpoints"]), selection_sha256=c.SELECTION_SHA,
                baseline_arrays_sha256=ref.ARRAYS_SHA, import_cuda_hidden=True, sealed_test_opened=False)


def checked_common(ref, windows):
    metadata = p.read(c.KIT / "val476_common_prefix.json")
    p.require(metadata["source_sha256"] == "2a9f27e23a03983a198068a5d27b6c127d931663f3e1fbddd1839ad1e7068513",
              "Common support extraction provenance mismatch")
    rows = metadata["windows"]
    p.require(sum(row["valid"] == 30 for row in rows) == 451, "Expected 451 common H30 windows")
    props, release_offsets = {}, []
    for window, row in zip(windows, rows, strict=True):
        episode, frame = window["episode_relative"], window["frame_index"]
        p.require((episode, frame, window["seed"]) == (row["episode"], row["frame"], row["seed"]),
                  "Archived common-window identity drift")
        if episode not in props:
            file = (ref.VAL / episode).resolve(strict=True)
            p.require(file.is_relative_to(ref.VAL.resolve()), "Validation episode escaped split")
            prop = p.read(file)["proprios"]
            grip = np.asarray(prop["gripper"]).reshape(-1)
            position = np.asarray(prop["tcp_pos"], dtype=np.float64)
            changes = np.flatnonzero((grip[:-1] == 0) & (grip[1:] == 1))
            release = int(changes[0]) if len(changes) == 1 else None
            props[episode] = grip, position, release
        grip, position, release = props[episode]
        held = grip[frame] == 0
        near = bool(held and release is not None and frame <= release
                    and np.linalg.norm(position[frame] - position[release]) <= .005)
        p.require(near == row["near"] and frame + row["valid"] < len(grip), "Common masks or measured proxy drift")
        offset = release - frame if release is not None and held else -1
        release_offsets.append(offset if 0 <= offset < 30 else None)
    return rows, release_offsets


class Persistent:
    def __init__(self, config, reference, policy):
        self.config, self.reference, self.policy = config, reference, policy
        self.model = None

    def reset(self):
        import gc
        import torch

        self.model = None
        gc.collect()
        torch.cuda.empty_cache()

    def restore(self, transfer, entry, recipe):
        import torch
        from mibot.models.VLA.XR1 import xr1
        from mibot.utils.tcp_continuation_checkpoint import tensor_hash, validate_checkpoint
        from mibot.utils.tcp_expanded_policy import inventories, promote_selected

        path = (transfer / entry["file"]).resolve(strict=True)
        p.require(path.is_relative_to(transfer) and p.sha(path) == entry["sha256"], "Transferred checkpoint bytes changed")
        saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        p.require(validate_checkpoint(saved, recipe, self.policy, check_values=False) == entry["step"]
                  and entry["calibration"] == saved["calibration"], "Offline continuation checkpoint binding drift")
        state = {name.removeprefix("model."): value for name, value in saved["state_dict"].items()}
        if self.model is None:
            cfg = dict(self.config["model"]["params"]["model"])
            p.require(cfg.pop("type") == "xr1", "Unexpected inference model")
            model = xr1(**cfg)
            raw = torch.load(self.reference.BASE, map_location="cpu", mmap=True, weights_only=True)
            model.load_state_dict({k.removeprefix("model."): v for k, v in raw["module"].items()}, strict=True)
            p.require(inventories(model)[c.POLICY] == self.policy and model.num_steps == 5,
                      "Live inference inventory or flow count differs")
            promote_selected(model, set(state))
            self.model = model.eval().requires_grad_(False).to("cuda:0")
        result = self.model.load_state_dict(state, strict=False)
        p.require(set(result.missing_keys) == set(self.model.state_dict()) - state.keys()
                  and not result.unexpected_keys, "Offline restore did not use every selected master")
        for name, param in self.model.named_parameters():
            if name in state:
                p.require(param.dtype == torch.float32 and tensor_hash(param) == tensor_hash(state[name]),
                          f"Offline restore retained stale or rounded FP32 master: {name}")
            else:
                p.require(param.dtype == torch.bfloat16, f"Inference frozen tensor not BF16: {name}")
        return self.model


def audit_attempt(path, entry, parity_identity):
    try:
        audit = p.read(p.verify_sidecar(path / "audit.json"))
        p.require(audit["entry"] == entry and audit["parity"] == parity_identity and audit["windows"] == 476,
                  "Checkpoint result identity mismatch")
        p.require(p.sha(path / "predictions.npz") == audit["predictions_sha256"], "Prediction array changed")
        return audit
    except (OSError, ValueError, RuntimeError, KeyError):
        return None


def worker(transfer, out, gpu):
    _, recipes, _ = transfer_info(transfer)
    plan = p.read(p.verify_sidecar(out / "plan.json"))
    p.require(plan["source_root"] == str(p.SOURCE_ROOT)
              and plan["transfer_sha256"] == p.sha(transfer / "candidates.json"),
              "Worker plan source or transfer identity drift")
    uuid = gpu_guard_shared(gpu, worker=True)
    p.require(plan["uuids"][str(gpu)] == uuid, "Unexpected worker UUID")
    assigned = plan["assignments"][str(gpu)]
    ref = historical_evaluator()
    config = p.read(transfer / "effective_config.json")
    root = out / f"gpu-{gpu}"
    root.mkdir(exist_ok=True)
    attempt = root / f"attempt-{time.time_ns()}"
    attempt.mkdir()
    parity = dict(uuid=uuid, a=plan["parity"][0]["sha256"], b=plan["parity"][1]["sha256"],
                  selection=c.SELECTION_SHA, source=plan["source"], cross_checkpoint=plan["parity"][0] != plan["parity"][1])
    pending = [entry for entry in assigned if not any(
        audit_attempt(path, entry, parity) for path in root.glob(f"attempt-*/{entry['label']}"))]
    if not pending:
        print(f"GPU {gpu} reusing {len(assigned)} verified results", flush=True)
        return
    import torch

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    chosen, _, _ = ref.prepare_windows(SUITE, config["data"]["params"]["train_datasets"])
    namespace_check()
    persistent = Persistent(config, ref.reference, p.read(transfer / "policy.json"))
    indices = np.linspace(0, len(chosen) - 1, 6, dtype=int).tolist()
    a, b = plan["parity"]

    def inference(entry, subset):
        gpu_guard_shared(gpu, worker=True, min_free=0)
        model = persistent.restore(transfer, entry, recipes[entry["run_id"]])
        return np.stack([ref.predict(model, chosen[i][0], chosen[i][1])[0] for i in subset])

    cold_a = inference(a, indices)
    persistent.reset()
    cold_b = inference(b, indices)
    for entry, cold in ((a, cold_a), (b, cold_b), (a, cold_a)):
        p.require(np.array_equal(inference(entry, indices), cold), "Cold vs persistent A-B-A prediction drift")
    p.exclusive_json(attempt / "parity.json", parity | dict(windows=indices, exact=True))
    for entry in pending:
        print(f"GPU {gpu} evaluating {entry['label']}", flush=True)
        target = attempt / entry["label"]
        target.mkdir()
        predictions = inference(entry, range(len(chosen)))
        path = target / "predictions.npz"
        np.savez_compressed(path, predictions=predictions,
                            samples=[window[0]["sample_index"] for window in chosen],
                            seeds=[window[0]["seed"] for window in chosen],
                            tokens=[window[2] for window in chosen], pixels=[window[3] for window in chosen])
        p.exclusive_json(target / "audit.json", dict(entry=entry, parity=parity, windows=len(predictions),
                         predictions_sha256=p.sha(path), peak_reserved=torch.cuda.max_memory_reserved()))
        p.write_sidecar(target / "audit.json")
        print(f"GPU {gpu} verified {entry['label']} ({len(predictions)} predictions)", flush=True)


def foreground(command, env, log, stream_label):
    with log.open("x", buffering=1) as stream:
        process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            stream.write(line)
            print(f"[{stream_label}] {line}", end="", flush=True)
        return process.wait()


def launch(transfer, out, gpus):
    p.require(len(set(gpus)) == 2, "Select two distinct physical GPU indices")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env = dict(os.environ, PYTHONPATH=str(p.SOURCE_ROOT / "xr1"), CUDA_VISIBLE_DEVICES="",
                   HF_HOME=str(HF), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                   TOKENIZERS_PARALLELISM="false", CUBLAS_WORKSPACE_CONFIG=":4096:8")
        for name in ("XR1_DOOSAN_OFFLINE_FRAME_ROOT", "XR1_DOOSAN_ZIP_CACHE_ROOT", "HF_HUB_CACHE",
                     "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
            env.pop(name, None)
        exe = [sys.executable, "-B", str(Path(__file__).resolve())]
        p.require(foreground([*exe, "preflight", str(transfer)], env,
                             out / f"preflight-{time.time_ns()}.log", "preflight") == 0, "Workstation preflight failed")
        common, _, manifest = transfer_info(transfer)
        entries = manifest["checkpoints"]
        p.require(entries, "No validated numbered candidates are available")
        uuids = {str(gpu): gpu_guard_shared(gpu) for gpu in gpus}
        p.require(len(set(uuids.values())) == 2, "GPU indices resolved to the same UUID")
        plan = dict(source=common["source_sha256"], source_root=str(p.SOURCE_ROOT),
                    transfer_sha256=p.sha(transfer / "candidates.json"), uuids=uuids,
                    parity=[entries[0], entries[-1]],
                    assignments={str(gpu): entries[i::2] for i, gpu in enumerate(gpus)})
        plan_path = out / "plan.json"
        if plan_path.exists():
            p.require(p.read(p.verify_sidecar(plan_path)) == plan, "Existing campaign plan differs")
        else:
            p.exclusive_json(plan_path, plan)
            p.write_sidecar(plan_path)
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=2) as pool:
            failures = [pool.submit(foreground, [*exe, "worker", str(transfer), str(out), str(gpu)],
                                    env | dict(CUDA_VISIBLE_DEVICES=uuids[str(gpu)]),
                                    out / f"gpu-{gpu}-{time.time_ns()}.log", f"GPU {gpu}")
                        for gpu in gpus if plan["assignments"][str(gpu)]]
            failures = [future.result() for future in failures]
        p.require(not any(failures), "Evaluation worker failed; completed audits are retained for restart")
        p.require(foreground([*exe, "finalize", str(transfer), str(out)], env,
                             out / f"finalize-{time.time_ns()}.log", "finalize") == 0, "CPU finalization failed")


def finalize(transfer, out):
    p.require(os.getenv("CUDA_VISIBLE_DEVICES") == "", "Finalize with CUDA hidden")
    common, _, manifest = transfer_info(transfer)
    plan = p.read(p.verify_sidecar(out / "plan.json"))
    p.require(plan["source"] == common["source_sha256"]
              and plan["transfer_sha256"] == p.sha(transfer / "candidates.json")
              and sorted(e["label"] for seq in plan["assignments"].values() for e in seq)
              == sorted(e["label"] for e in manifest["checkpoints"]), "Wrong finalization campaign plan")
    ref = historical_evaluator()
    archived = p.read(p.KIT / "reference/evaluator/local_preflight.json")
    p.verify_files(ref.VAL, archived["validation_json_sha256"])
    windows = ref.selection(SUITE)["windows"]
    refs = p.read(p.KIT / "reference/evaluator/muon48_metrics.json")
    index, releases = checked_common(ref, windows)
    p.require(p.sha(ref.REFERENCE_ARRAYS) == ref.ARRAYS_SHA, "Saved historical prediction archive changed")
    with np.load(ref.REFERENCE_ARRAYS, allow_pickle=False) as arrays:
        bp = arrays["muon48_prediction_physical"]
        truth = arrays["muon48_target_physical"]
        masks = arrays["muon48_action_mask"].astype(bool)
    data = p.read(transfer / "effective_config.json")["data"]["params"]["train_datasets"]
    from mibot.utils.io import ACTION_EPS

    mean, std = np.asarray(data["mean"], np.float32), np.asarray(data["std"], np.float32) + ACTION_EPS
    baseline = [window_metrics(bp[i], truth[i], masks[i], (bp[i] - truth[i]) / std, row["valid"], releases[i])
                for i, row in enumerate(index)]
    checks = [
        ([i for i, w in enumerate(windows) if "/vertical_insertion/square_peg/" in w["episode_relative"]],
         "h8_xy_mm", .2112091029678518),
        ([i for i, row in enumerate(index) if row["near"]], "h8_xyz_mm", .20984623767659005),
        (list(range(476)), "h3_xyz_mm", .10932197612763965),
        (list(range(476)), "h8_xyz_mm", .32474597734308613),
    ]
    for slots, key, expected in checks:
        p.require(abs(np.mean([baseline[i][key] for i in slots]) - expected) < 2e-6,
                  f"Saved Muon48 pairing differs for {key}")
    reports, audited, by_arm = {}, {}, {run_id: {} for run_id in c.VARIANTS}
    archive = {}
    for gpu, entries in plan["assignments"].items():
        parity = dict(uuid=plan["uuids"][gpu], a=plan["parity"][0]["sha256"], b=plan["parity"][1]["sha256"],
                      selection=c.SELECTION_SHA, source=plan["source"],
                      cross_checkpoint=plan["parity"][0] != plan["parity"][1])
        for entry in entries:
            label = entry["label"]
            attempts = sorted((out / f"gpu-{gpu}").glob(f"attempt-*/{label}"))
            valid = [path for path in attempts if audit_attempt(path, entry, parity)]
            p.require(len(valid) > 0, f"Missing audited results for {label}")
            result = valid[-1]
            p.require(p.read(result.parent / "parity.json") == parity | dict(
                windows=np.linspace(0, 475, 6, dtype=int).tolist(), exact=True), "Missing exact prediction parity")
            with np.load(result / "predictions.npz", allow_pickle=False) as arrays:
                predictions = arrays["predictions"]
                p.require(predictions.shape == (476, 30, 60) and np.isfinite(predictions).all()
                          and arrays["samples"].tolist() == [w["sample_index"] for w in windows]
                          and arrays["seeds"].tolist() == [w["seed"] for w in windows]
                          and arrays["tokens"].tolist() == [r["input_token_sha256"] for r in refs]
                          and arrays["pixels"].tolist() == [r["input_pixel_sha256"] for r in refs],
                          "Audit failed frozen observation or anchor parity")
            physical = predictions * std + mean
            rows = [window_metrics(physical[i], truth[i], masks[i],
                                   predictions[i] - (truth[i] - mean) / std, row["valid"], releases[i])
                    for i, row in enumerate(index)]
            reports[label] = summarize(rows, baseline, windows, index)
            by_arm[entry["run_id"]][entry["step"]] = rows
            audited[label] = dict(gpu=gpu, weights_sha256=entry["sha256"],
                                  predictions_sha256=p.sha(result / "predictions.npz"),
                                  audit_sha256=p.sha(result / "audit.json"))
            for file in (*result.iterdir(), result.parent / "parity.json"):
                archive[file.relative_to(out).as_posix()] = file
            stats = out / f"{label}-windows.json"
            payload = dict(windows=rows, baseline_reference_sha256=ref.ARRAYS_SHA)
            if stats.exists():
                p.require(p.read(stats) == payload, "Previous window report differs")
            else:
                p.exclusive_json(stats, payload)
            archive[stats.name] = stats
    decision = select(reports)
    if plan["parity"][0] == plan["parity"][1]:
        decision.update(selected="Muon48", blocked="Only one distinct evaluated checkpoint; no cross-checkpoint A-B-A")
    generalist, alignment = by_arm.values()
    paired_arms = {str(step): summarize(alignment[step], generalist[step], windows, index)
                   for step in sorted(generalist.keys() & alignment.keys())}
    selection_report = dict(selection_sha256=c.SELECTION_SHA, common_h30=451, selection=decision,
                            reports=reports, alignment_vs_generalist_at_equal_local_step=paired_arms,
                            baseline_reference_sha256=ref.ARRAYS_SHA, audited=audited,
                            near_release="held observation within 5 mm of the unique measured pre-release observation",
                            sealed_test_opened=False, evaluated_predictions=476 * len(audited),
                            missing_numbered=manifest["missing_numbered"])
    receipt = out / "evaluation_receipt.json"
    if receipt.exists():
        p.require(p.read(p.verify_sidecar(receipt)) == selection_report, "Existing evaluation receipt differs")
    else:
        p.exclusive_json(receipt, selection_report)
        p.write_sidecar(receipt)
    compare = out / "comparison.csv"
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["checkpoint", "group", "metric", "candidate", "muon48", "difference",
                     "ci95_low", "ci95_high", "episodes", "windows", "max_ratio"])
    for label, grouped in sorted(reports.items()):
        for (group, metric), cutoff in GATES.items():
            row = grouped[group][metric]
            writer.writerow([label, group, metric, row["candidate"], row["baseline"],
                             row["difference"], *row["ci95"], row["episodes"], row["windows"], cutoff])
    comparison = stream.getvalue().encode()
    if compare.exists():
        p.require(compare.read_bytes() == comparison, "Previous comparison report differs")
    else:
        with compare.open("xb") as file:
            file.write(comparison)
        p.write_sidecar(compare)
    p.verify_sidecar(compare)
    archive.update({file.name: file for file in (compare, compare.with_suffix(".csv.sha256"))})
    archive.update({file.name: file for file in (receipt, receipt.with_suffix(".json.sha256"),
                                                out / "plan.json", out / "plan.json.sha256")})
    archive.update({log.name: log for log in out.glob("*.log") if not log.name.startswith("finalize-")})
    training = p.verify_sidecar(transfer / "training-combined-evidence.zip")
    archive[training.name] = training
    archive[training.name + ".sha256"] = training.with_name(training.name + ".sha256")
    # Keep one immutable combined bundle. A repeat finalize verifies the same results;
    # newer recovery logs remain independently available in the evidence directory.
    bundle = out / "combined-evidence.zip"
    if bundle.exists():
        import zipfile
        with zipfile.ZipFile(p.verify_sidecar(bundle)) as existing:
            archive = {name: archive[name] for name in existing.namelist()}
    evidence_zip(bundle, archive)
    print(f"VAL476 verified {selection_report['evaluated_predictions']} predictions, selected {decision['selected']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for action in ("preflight", "run", "worker", "finalize"):
        command = sub.add_parser(action)
        command.add_argument("transfer", type=Path)
        if action != "preflight":
            command.add_argument("output", type=Path)
        if action == "run":
            command.add_argument("--gpus", type=int, nargs=2, required=True)
        if action == "worker":
            command.add_argument("gpu", type=int)
    args = parser.parse_args()
    transfer = args.transfer.resolve(strict=True)
    if args.command == "preflight":
        print(preflight(transfer), flush=True)
    elif args.command == "run":
        launch(transfer, args.output.resolve(), args.gpus)
    elif args.command == "worker":
        worker(transfer, args.output.resolve(strict=True), args.gpu)
    else:
        finalize(transfer, args.output.resolve(strict=True))
