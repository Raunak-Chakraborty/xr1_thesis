#!/usr/bin/env python3
"""Persistent dual-device evaluation of new checkpoints on frozen offline inputs."""
import argparse
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE / "reference/evaluator"))
# Use the actual historical metrics and preflight constants carried in the archive.
import driver as reference
sys.path.append(str(HERE / "reference/dual_provenance"))
from dual_common import gpu_guard

from mibot.utils import joint_expanded_contract as c
from mibot.utils import tcp_expanded_contract as upstream
from mibot.utils.joint_converter import DOCUMENTED_TIMING
from mibot.utils.joint_expanded_evaluation import (
    common_masks, joint_target, nominal_derivatives, observation_batch, sha_tensor, summaries,
)
from mibot.utils.doosan_joint_action import decode_joint_targets

SSD = Path("/mnt/robotics_ssd/ktt_rc_robotics_thesis")
VAL = Path("/home/ktt_rc/robotics_thesis/xr1_lab/datasets/doosan_xr1_force_free_language_v2/splits/val")
HF = SSD / "xr1_inference_workspace_v1/hf_cache"
RESULTS = SSD / "xr1_offline_evaluation/joint_observation_relative_muon_expanded_v2/results"
REFERENCE_ARRAYS = SSD / "xr1_offline_evaluation/job6271818_v1/reference476.npz"
ARRAYS_SHA = "7b91ae673eeae041069a30086c02e18642c60715b0ea2764e93d12639cdc1381"
SELECTIONS = {
    "val476": ("selection476.json", "90d90e94c370990a874dd51becf6cd1c9c8e9fb31efa608b4f1612bb6595ac96", 476),
}


def selection(stage):
    name, checksum, count = SELECTIONS[stage]
    path = HERE / "reference/evaluator" / name
    c.require(c.sha(path) == checksum, "Frozen evaluation selection changed")
    result = c.read(path)
    c.require(result["split"] == "val" and result["action_horizon"] == 30
              and len(result["windows"]) == count, "Frozen validation selection schema changed")
    return result


def prepared_transfer(transfer, *, check_checkpoint_files=True):
    receipt = c.verify_prepared(transfer, workstation=True)
    recipe = c.read(transfer / "recipe.json")
    config = c.read(transfer / "effective_config.json")
    params = config["model"]["params"]["model"]
    original = c.read(reference.LEGACY)["model"]["params"]["model"]
    keys = {"type", "async_train", "motion_focus_loss", "freq_excluded_dims", "action_contract"}
    c.require({k: v for k, v in params.items() if k not in keys} ==
              {k: v for k, v in original.items() if k not in keys}, "Frozen inference architecture changed")
    candidates_file = c.verify_sidecar(transfer / "candidates.json")
    candidates = c.read(candidates_file)
    c.require(candidates["schema"] == "xr1-joint-expanded-eval-candidates-v2"
              and candidates["cpu_receipt_sha256"] == c.sha(transfer / "cpu_receipt.json"), "Wrong candidate manifest")
    entries = candidates["checkpoints"]
    c.require(len(entries) >= 2 and len({entry["label"] for entry in entries}) == len(entries)
              and len({entry["sha256"] for entry in entries}) == len(entries),
              "At least two distinct new checkpoints are required for A-B-A replay")
    c.require(c.manifest(transfer / "CHECKPOINTS.sha256") ==
              {entry["file"]: entry["sha256"] for entry in entries}, "Separate checkpoint checksums disagree")
    for entry in entries:
        name = f"joint-{entry['step']:06d}" + ("-graceful" if entry["graceful"] else "")
        c.require(type(entry["step"]) is int and 1 <= entry["step"] <= c.STEPS
                  and re.fullmatch(r"[a-f0-9]{64}", entry["sha256"])
                  and entry["label"] == name and entry["file"] == f"checkpoints/{name}.ckpt",
                  "Unexpected candidate path or checkpoint identity")
        path = (transfer / entry["file"]).resolve(strict=True)
        c.require(path.is_relative_to(transfer) and (not check_checkpoint_files or c.sha(path) == entry["sha256"]),
                  f"Candidate hash changed: {path}")
    return recipe, config, c.read(transfer / "policy_inventories.json")[c.PRIMARY], entries


def preflight(transfer, stage, *, protocol=None, check_checkpoint_files=True):
    c.require(SSD.parent.is_mount() and VAL.is_dir() and REF_PROCESSOR.is_dir() and HF.is_dir(),
              "Workstation paths are unavailable")
    c.require(c.sha(REFERENCE_ARRAYS) == ARRAYS_SHA, "Original reference target/mask archive differs")
    c.require(c.sha(reference.BASE) == c.BASE_SHA, "Workstation released base hash mismatch")
    pre = c.read(HERE / "reference/evaluator/local_preflight.json")
    c.require(c.sha(reference.LEGACY) == pre["legacy_config_sha256"]
              and c.sha(reference.REF) == pre["reference_config_sha256"], "Historical evaluator configs changed")
    c.require(reference.source_hashes() == pre["source_sha256"], "Historical workstation XR-1 source changed")
    upstream.normalizations(c.read(reference.REF)["data"]["params"]["train_datasets"])
    c.verify_files(VAL, pre["validation_json_sha256"])
    names = {path.relative_to(VAL).as_posix() for path in VAL.rglob("*.json")}
    c.require(names == set(pre["validation_json_sha256"]) and len(names) == 34, "Frozen validation inventory differs")
    selection(stage)
    prepare = prepared_transfer if protocol is None else protocol.prepared_transfer
    result = prepare(transfer, check_checkpoint_files=check_checkpoint_files)
    print(f"XR1_JOINT_WORKSTATION_INPUTS=PASS stage={stage} sealed_test_opened=false", flush=True)
    return result


REF_PROCESSOR = reference.WORK / "processor/processor/Qwen3-VL-4B-Instruct"


def prepare_windows(stage, train_cfg, policy, *, progress=False):
    """Cache immutable observation inputs before building joint targets."""
    from transformers import AutoProcessor
    from mibot.data.datasets.doosan_json_dataset import DoosanValidationDataset

    chosen = selection(stage)
    train_data = copy.deepcopy(train_cfg)
    train_data.update(paths=[str(VAL)], batch_size=1, num_workers=0, deterministic_replay=False)
    dataset = DoosanValidationDataset({"max_steps": 1, "train_datasets": train_data})
    c.require(len(dataset) == chosen["validation_frame_count"], "Frozen validation frame mapping changed")
    processor = AutoProcessor.from_pretrained(str(REF_PROCESSOR), local_files_only=True)
    refs = c.read(HERE / "reference/evaluator/muon48_metrics.json")
    observations, input_cache = [], {}
    for i, (window, ref) in enumerate(zip(chosen["windows"], refs, strict=True), 1):
        index, frame = int(window["sample_index"]), int(window["frame_index"])
        row = dataset.samples[index]
        episode = Path(row["file"]).relative_to(VAL).as_posix()
        c.require(episode == window["episode_relative"] == ref["episode"]
                  and row["frame_index"] == frame == ref["frame_index"]
                  and all(window[k] == ref[k] for k in ("seed", "sample_index", "suite", "repeat")),
                  "Frozen window, prompt, or noise seed changed")
        key = (index, int(window["prompt_seed"]))
        if key not in input_cache:
            batch = observation_batch(dataset, dataset._read_json(row["file"]), frame, key[1], processor)
            input_cache[key] = (batch, {name: sha_tensor(batch[field]) for name, field in (
                ("token", "input_ids"), ("pixel", "pixel_values"), ("state", "state"),
                ("camera_grid", "image_grid_thw"), ("generation_mask", "action_mask"))})
        batch, identity = input_cache[key]
        c.require(identity["token"] == ref["input_token_sha256"] and identity["pixel"] == ref["input_pixel_sha256"],
                  f"Frozen token/pixel identity differs: {episode}/{frame}")
        observations.append((window, batch, identity))
        if progress and (i == 1 or i % 32 == 0 or i == len(refs)):
            print(f"PREPARE_INPUTS {i}/{len(refs)} unique={len(input_cache)}", flush=True)
    targets = []
    with np.load(REFERENCE_ARRAYS, allow_pickle=False) as arrays:
        masks, truth = arrays["muon48_action_mask"], arrays["muon48_target_physical"]
        for (window, _, _), historical_mask, historical_truth in zip(observations, masks, truth, strict=True):
            row = dataset.samples[int(window["sample_index"])]
            q, raw, mask, held = joint_target(dataset._read_json(row["file"]), window["episode_relative"],
                                              row["frame_index"], policy)
            common = common_masks(mask, historical_mask, raw, historical_truth)
            targets.append((q, raw, mask, common, held))
    print(f"XR1_JOINT_PREPARED={len(observations)} stage={stage}", flush=True)
    return observations, targets


def predict(model, window, batch):
    import torch

    payload = {key: value.to("cuda:0") if isinstance(value, torch.Tensor) else value
               for key, value in batch.items()}
    torch.manual_seed(window["seed"])
    torch.cuda.manual_seed_all(window["seed"])
    torch.cuda.synchronize()
    start = time.monotonic()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        value = model.generate(payload)
    torch.cuda.synchronize()
    c.require(value.shape == (1, 30, 60) and torch.isfinite(value).all(), "Invalid normalized prediction")
    return value.float().cpu().numpy()[0], time.monotonic() - start


def worker(transfer, stage, plan_path, *, protocol=None):
    import mibot
    import mibot.utils
    from mibot.utils.joint_expanded_checkpoint import PersistentJointRestore, binding
    from mibot.utils.tcp_expanded_policy import inventories

    started = time.monotonic()
    plan_path = c.verify_sidecar(plan_path)
    if protocol is None:
        c.require(plan_path.parent.parent.parent == RESULTS.resolve(), "Use a plan issued by the isolated driver")
    # Retain the source paths used by the archived evaluator for generation and image preparation.
    historical = reference.SOURCE / "mibot"
    mibot.__path__.insert(0, str(historical))
    mibot.utils.__path__.insert(0, str(historical / "utils"))
    import torch
    from transformers.utils.hub import cached_file
    from mibot.models.VLA.XR1 import xr1

    plan = c.read(plan_path)
    root = plan_path.parent
    prepare = prepared_transfer if protocol is None else protocol.prepared_transfer
    recipe, config, report, entries = prepare(transfer, check_checkpoint_files=False)
    c.require(all(entry in entries for entry in plan["entries"] + plan["parity"]),
              "Worker plan contains an unlisted checkpoint")
    campaign = None if protocol is None else protocol.verify_plan(plan_path, plan, entries, transfer)
    opt = c.read(transfer / "optimizer_contract.json")
    policy = c.read(transfer / "qualification.json")["policy"]
    model_cfg = dict(config["model"]["params"]["model"])
    c.require(model_cfg.pop("type") == c.MODEL_TYPE, "Unexpected joint candidate architecture")
    del model_cfg["action_contract"]
    model_cfg["freq_excluded_dims"] = [17, 18, 19]  # Historical inference-only constructor setting.
    expected = (binding(recipe, report, c.sha(transfer / "effective_config.json")) if protocol is None
                else protocol.binding_for(transfer, recipe, report, opt, entries[0]))
    path = Path(cached_file("Qwen/Qwen3-VL-4B-Instruct", "config.json", local_files_only=True))
    c.require(c.digest({"config.json": c.sha(path)}) == expected["architecture_sha256"], "Qwen architecture bytes changed")
    if protocol is None:
        c.require(torch.cuda.device_count() == 1 and gpu_guard(plan["gpu"], own_pid=os.getpid(), min_free=16384)
                  == os.getenv("CUDA_VISIBLE_DEVICES"), "Persistent worker did not bind one independent GPU")
    else:
        startup_gpu = protocol.verify_worker_gpu(torch, plan)
        print(f"PREPARE_INPUTS starting {stage}", flush=True)

    def runtime_gpu():
        if protocol is None:
            return gpu_guard(plan["gpu"], own_pid=os.getpid(), min_free=0)
        return protocol.shared_gpu(plan["gpu"], expected_uuid=plan["gpu_uuid"], min_free=0)

    torch.set_num_threads(4)
    observations, targets = prepare_windows(stage, c.read(reference.REF)["data"]["params"]["train_datasets"], policy,
                                            progress=protocol is not None)
    seeds = sorted({window["seed"] for window, _, _ in observations})
    noise_hash = {seed: sha_tensor(torch.randn((1, 30, 60), dtype=torch.bfloat16, device="cuda:0",
                                               generator=torch.Generator(device="cuda:0").manual_seed(seed)))
                  for seed in seeds}
    data = config["data"]["params"]["train_datasets"]

    def base_factory(meta):
        c.require(meta["base_sha256"] == c.BASE_SHA, "Wrong joint checkpoint base")
        model = xr1(**model_cfg)
        c.require(model.num_steps == 5 and model.action_shape == (30, 60), "Inference horizon or flow steps changed")
        base = torch.load(reference.BASE, map_location="cpu", mmap=True, weights_only=True)
        c.require(set(base) == {"module"}, "Released base state schema changed")
        model.load_state_dict({k.removeprefix("model."): v for k, v in base["module"].items()}, strict=True)
        return model

    adapter = (PersistentJointRestore(base_factory, "cuda:0", inventories, optimizer_spec=opt)
               if protocol is None else protocol.adapter(base_factory, inventories))

    verified_stamps = {}

    def restore(entry):
        runtime_gpu()
        if protocol is not None:
            phase = "loading selected masters" if adapter.model is not None else "loading released base and selected masters"
            print(f"CHECKPOINT {entry['label']} {phase}", flush=True)
        path = (transfer / entry["file"]).resolve(strict=True)
        if path not in verified_stamps:
            stamp = c.file_stamp(path)
            c.require(path.is_relative_to(transfer), "Checkpoint escaped the transfer directory")
            sidecar = root / f"{entry['label']}.checkpoint.sha256"
            c.require(sidecar.read_text().split() == [entry["sha256"], path.name], "Wrong planned checkpoint checksum")
            c.verify_sidecar(path, sidecar)
            verified_stamps[path] = stamp
        c.require(c.file_stamp(path) == verified_stamps[path], f"Candidate changed during persistent evaluation: {path}")
        checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        c.require(checkpoint.get("global_step") == entry["step"], "Candidate checkpoint global step mismatch")
        if protocol is not None:
            meta = protocol.binding_for(transfer, recipe, report, opt, entry)
            model = adapter.switch(checkpoint, meta, report, optimizer_spec=opt)
            c.require(c.file_stamp(path) == verified_stamps[path], f"Candidate changed during checkpoint restore: {path}")
            print(f"CHECKPOINT_READY {entry['label']}", flush=True)
            return model
        return adapter.switch(checkpoint, expected, report)

    def outputs_for(entry, indices):
        model = restore(entry)
        return [predict(model, *observations[i][:2])[0] for i in indices]

    observation_identity = c.digest([dict(window=w, inputs=identity, noise_sha256=noise_hash[w["seed"]])
                                    for w, _, identity in observations])
    if protocol is None:
        indices = np.linspace(0, len(observations) - 1, 6, dtype=int).tolist()
        a, b = plan["parity"]
        cold_a = outputs_for(a, indices)
        adapter.reset()
        cold_b = outputs_for(b, indices)
        hot_a, hot_b, back_a = (outputs_for(entry, indices) for entry in (a, b, a))
        for cold, warm in ((cold_a, hot_a), (cold_b, hot_b), (cold_a, back_a)):
            c.require(all(np.array_equal(x, y) for x, y in zip(cold, warm, strict=True)), "Persistent A-B-A output parity failed")
        c.exclusive_json(root / "parity.json", dict(gpu=plan["gpu"], windows=indices, checkpoint_a=a["sha256"],
                                                    checkpoint_b=b["sha256"], exact=True, stage=stage))
    else:
        c.require(observation_identity == campaign["observation_identity"],
                  "Prepared input/token/pixel/noise identities differ from the frozen historical campaign")
        protocol.verify_switching(restore, adapter, lambda model, i: predict(model, *observations[i][:2])[0],
                                  plan, root, observation_identity)
    for entry in plan["entries"]:
        out = root / entry["label"]
        out.mkdir(exist_ok=False)
        model = restore(entry)
        stats, hashes, predictions = [], {}, []
        for i, ((window, batch, identity), (q, raw, mask, common, held)) in enumerate(
                zip(observations, targets, strict=True), 1):
            if i % 32 == 1:
                runtime_gpu()
            pnorm, elapsed = predict(model, window, batch)
            pred = decode_joint_targets(pnorm, q, data["mean"], data["std"])
            stats.append(dict(window=window, input_sha256=identity, noise_sha256=noise_hash[window["seed"]],
                              latency_seconds=elapsed, joint_counts=mask.sum(axis=0).tolist(),
                              common_counts=common.sum(axis=0).tolist()))
            path = out / f"window_{i:03d}.npz"
            np.savez_compressed(path, prediction_normalized=pnorm[:, :7], prediction_absolute_rad_and_gripper=pred,
                                observation_q_rad=q, target_observation_relative_rad_and_gripper=raw[:, :7],
                                joint_mask=mask[:, :7], common_mask=common[:, :7],
                                sample_index=window["sample_index"], seed=window["seed"])
            hashes[path.name] = c.sha(path)
            predictions.append(pred)
            if protocol is not None and (i == 1 or i % 32 == 0 or i == len(observations)):
                print(f"PREDICTIONS {entry['label']} {i}/{len(observations)}", flush=True)
        q, raw, mask, common, held = zip(*targets, strict=True)
        report_metrics = summaries(predictions, q, raw, mask, common, held,
                                   [window["suite"] for window, _, _ in observations])
        if policy["timing"] == DOCUMENTED_TIMING:
            report_metrics["derivative_diagnostics"] = nominal_derivatives(
                predictions, q, raw, mask, policy["nominal_period_seconds"],
            )
        report_metrics.update(timing_provenance=policy["timing"], fk="requires_calibrated_M1013_and_TCP_transform")
        c.exclusive_json(out / "metrics.json", dict(model=entry["label"], windows=stats, summary=report_metrics))
        provenance = {} if protocol is None else dict(
            continuation=protocol.result_binding(entry, campaign), attempt=plan["attempt"], gpu=plan["gpu"],
            gpu_uuid=plan["gpu_uuid"], parity_sha256=c.sha(root / "parity.json"))
        c.exclusive_json(out / "audit.json", dict(
            schema="xr1-joint-expanded-val476-result-v2", stage=stage, new_checkpoint_sha256=entry["sha256"],
            representation=c.REPRESENTATION, windows=len(observations), sealed_test_opened=False,
            historical_token_pixel_parity=True, observation_identity=observation_identity,
            metrics_sha256=c.sha(out / "metrics.json"), prediction_sha256=hashes,
            peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
            **provenance,
        ))
        publish = c.write_sidecar if protocol is None else protocol.publish_sidecar
        publish(out / "audit.json")
        print(f"EVALUATION_AUDIT=PASS {entry['label']} {stage}", flush=True)
    if protocol is not None:
        gpu = runtime_gpu()
        metrics = dict(elapsed_seconds=time.monotonic() - started, gpu=plan["gpu"], gpu_uuid=plan["gpu_uuid"],
                       startup_free_mib=startup_gpu["free_mib"], finish_free_mib=gpu["free_mib"],
                       total_mib=gpu["total_mib"], peak_allocated=torch.cuda.max_memory_allocated(),
                       peak_reserved=torch.cuda.max_memory_reserved(), checkpoints=len(plan["entries"]))
        c.exclusive_json(root / "worker_summary.json", metrics)
        protocol.publish_sidecar(root / "worker_summary.json")
        print(f"WORKER_DONE {json.dumps(metrics, sort_keys=True)}", flush=True)


def worker_env(uuid):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, HF_HOME=str(HF), HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               MAX_LENGTH="12288", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    for key in ("XR1_DOOSAN_ZIP_CACHE_ROOT", "XR1_DOOSAN_OFFLINE_FRAME_ROOT", "HF_HUB_CACHE",
                "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        env.pop(key, None)
    return env


def run(transfer, stage, out, gpu_ids):
    _, _, _, entries = preflight(transfer, stage)
    c.require(out.parent == RESULTS.resolve() and len(set(gpu_ids)) == 2,
              "Use a fresh dedicated result root and two independent GPUs")
    uuids = [gpu_guard(gpu) for gpu in gpu_ids]
    c.require(len(set(uuids)) == 2, "Both workers would use the same GPU")
    out.mkdir(parents=True, exist_ok=False)
    children = []
    for i, (gpu, uuid) in enumerate(zip(gpu_ids, uuids, strict=True)):
        root = out / f"gpu-{gpu}"
        root.mkdir(exist_ok=False)
        plan = dict(gpu=gpu, entries=entries[i::2], parity=entries[:2])
        file = root / "plan.json"
        c.exclusive_json(file, plan)
        c.write_sidecar(file)
        for entry in {e["label"]: e for e in plan["entries"] + plan["parity"]}.values():
            with (root / f"{entry['label']}.checkpoint.sha256").open("x") as stream:
                stream.write(f"{entry['sha256']}  {Path(entry['file']).name}\n")
        with (root / "worker.log").open("x") as stream:
            children.append(subprocess.Popen(
                [sys.executable, "-B", str(Path(__file__).resolve()), "worker", str(transfer), stage, str(file)],
                env=worker_env(uuid), stdout=stream, stderr=subprocess.STDOUT))
    status = [proc.wait() for proc in children]
    c.require(status == [0, 0], f"Persistent worker failed, inspect immutable result staging: {status}")
    results = {}
    for gpu in gpu_ids:
        parity = c.read(out / f"gpu-{gpu}" / "parity.json")
        c.require(parity["exact"] and parity["checkpoint_a"] == entries[0]["sha256"]
                  and parity["checkpoint_b"] == entries[min(1, len(entries)-1)]["sha256"], "Missing worker A-B-A receipt")
    for i, entry in enumerate(entries):
        result = out / f"gpu-{gpu_ids[i%2]}" / entry["label"]
        audit = c.read(c.verify_sidecar(result / "audit.json"))
        c.verify_files(result, audit["prediction_sha256"] | {"metrics.json": audit["metrics_sha256"]})
        c.require(audit["new_checkpoint_sha256"] == entry["sha256"]
                  and audit["representation"] == c.REPRESENTATION and audit["windows"] == 476,
                  "Final candidate evaluation receipt differs")
        results[entry["label"]] = dict(audit=audit, summary=c.read(result / "metrics.json")["summary"])
    c.require(len({value["audit"]["observation_identity"] for value in results.values()}) == 1,
              "Dual workers did not use the same observations and paired noise")
    c.exclusive_json(out / "comparison.json", {label: row["summary"] for label, row in results.items()})
    c.write_sidecar(out / "comparison.json")
    c.exclusive_json(out / "evaluation_receipt.json", dict(
        schema="xr1-joint-expanded-eval-receipt-v2", stage=stage, cuda_workers=2,
        parity="exact_A_B_A",
        candidates=len(entries), historical_checkpoint_runs=0, sealed_test_opened=False,
        observation_identity=next(iter(results.values()))["audit"]["observation_identity"],
        comparison_sha256=c.sha(out / "comparison.json"),
    ))
    c.write_sidecar(out / "evaluation_receipt.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run", "worker"):
        cli = sub.add_parser(name)
        cli.add_argument("transfer", type=Path)
        cli.add_argument("stage", choices=list(SELECTIONS))
        if name == "run":
            cli.add_argument("output", type=Path)
            cli.add_argument("--gpus", type=int, nargs=2, required=True)
        if name == "worker":
            cli.add_argument("plan", type=Path)
    args = parser.parse_args()
    transfer = args.transfer.resolve(strict=True)
    if args.command == "prepare":
        preflight(transfer, args.stage)
    elif args.command == "run":
        run(transfer, args.stage, args.output.resolve(), args.gpus)
    else:
        worker(transfer, args.stage, args.plan.resolve(strict=True))


if __name__ == "__main__":
    main()
