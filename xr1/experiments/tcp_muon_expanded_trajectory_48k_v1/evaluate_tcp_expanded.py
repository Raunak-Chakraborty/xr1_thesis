#!/usr/bin/env python3
"""Persistent dual-device evaluation of new checkpoints on frozen offline inputs."""
import argparse
import copy
import csv
import hashlib
import json
import os
import random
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
from metrics import calculate, row_metrics, write_report
sys.path.append(str(HERE / "reference/dual_provenance"))
from dual_common import gpu_guard

from mibot.utils import tcp_expanded_contract as c

SSD = Path("/mnt/robotics_ssd/ktt_rc_robotics_thesis")
VAL = Path("/home/ktt_rc/robotics_thesis/xr1_lab/datasets/doosan_xr1_force_free_language_v2/splits/val")
HF = SSD / "xr1_inference_workspace_v1/hf_cache"
RESULTS = SSD / "xr1_offline_evaluation/tcp_muon_expanded_trajectory_48k_v1/results"
REFERENCE_ARRAYS = SSD / "xr1_offline_evaluation/job6271818_v1/reference476.npz"
ARRAYS_SHA = "7b91ae673eeae041069a30086c02e18642c60715b0ea2764e93d12639cdc1381"
SELECTIONS = {
    "val476": ("selection476.json", "90d90e94c370990a874dd51becf6cd1c9c8e9fb31efa608b4f1612bb6595ac96", 476),
    "alignment72": ("selection_alignment72.json", "9acd2979166bfc3e208e8c94b839c33f49374edf7847ca7cfd287ac9f9e6567a", 72),
}


def selection(stage):
    name, checksum, count = SELECTIONS[stage]
    path = HERE / "reference/evaluator" / name
    c.require(c.sha(path) == checksum, "Frozen evaluation selection changed")
    result = c.read(path)
    c.require(result["split"] == "val" and result["action_horizon"] == 30
              and len(result["windows"]) == count, "Frozen validation selection schema changed")
    return result


def prepared_transfer(transfer):
    receipt_file = c.verify_sidecar(transfer / "cpu_receipt.json")
    receipt = c.read(receipt_file)
    c.require(receipt["schema"] == c.RECEIPT_SCHEMA and receipt["status"] == "FINALIZED"
              and receipt["experiment"] == c.EXPERIMENT and receipt["policy"] == c.PRIMARY
              and receipt["baseline_job"] == 5888912 and receipt["parent"] == c.PARENT
              and receipt["base_sha256"] == c.BASE_SHA and receipt["source_sha256"] == c.digest(c.package_files()),
              "Transfer requires the reviewed CPU receipt and exact source package")
    names = ("effective_config.json", "recipe.json", "policy_inventories.json", "optimizer_contract.json")
    bindings = {name: receipt["prepared_files"][name] for name in names}
    c.verify_files(transfer, bindings)
    recipe = c.read(transfer / "recipe.json")
    c.require(recipe["schema"] == "xr1-tcp-expanded-recipe-v1" and recipe["policy"] == c.PRIMARY
              and recipe["source_sha256"] == receipt["source_sha256"] and recipe["base_sha256"] == c.BASE_SHA
              and recipe["normalizations"] == c.NORM and recipe["schedule_sha256"] == c.SCHEDULE_SHA
              and recipe["model_architecture_sha256"] == c.digest(
                  {"config.json": recipe["processor_files_sha256"]["config.json"]}),
              "Inference recipe binding differs")
    config = c.read(transfer / "effective_config.json")
    c.normalizations(config["data"]["params"]["train_datasets"])
    p = config["model"]["params"]["model"]
    legacy = c.read(reference.LEGACY)["model"]["params"]["model"]
    fields = {"async_train", "motion_focus_loss"}
    c.require({k: v for k, v in p.items() if k not in fields} ==
              {k: v for k, v in legacy.items() if k not in fields}, "Historical inference architecture drift")
    c.require(p["async_train"] == recipe["async_train"], "Expanded effective config mismatch")
    candidates_file = c.verify_sidecar(transfer / "candidates.json")
    candidates = c.read(candidates_file)
    c.require(candidates["schema"] == "xr1-tcp-expanded-eval-candidates-v1"
              and candidates["cpu_receipt_sha256"] == c.sha(receipt_file), "Wrong candidate manifest")
    entries = candidates["checkpoints"]
    c.require(len(entries) >= 2 and len({entry["label"] for entry in entries}) == len(entries)
              and len({entry["sha256"] for entry in entries}) == len(entries),
              "At least two distinct new checkpoints are required for A-B-A replay")
    c.require(c.manifest(transfer / "CHECKPOINTS.sha256") ==
              {entry["file"]: entry["sha256"] for entry in entries}, "Separate checkpoint checksums disagree")
    for entry in entries:
        name = f"motion-{entry['step']:06d}" + ("-graceful" if entry["graceful"] else "")
        c.require(type(entry["step"]) is int and 1 <= entry["step"] <= c.STEPS
                  and re.fullmatch(r"[a-f0-9]{64}", entry["sha256"])
                  and entry["label"] == name and entry["file"] == f"checkpoints/{name}.ckpt",
                  "Unexpected candidate path or checkpoint identity")
        path = (transfer / entry["file"]).resolve(strict=True)
        c.require(path.is_relative_to(transfer) and c.sha(path) == entry["sha256"],
                  f"Candidate hash changed: {path}")
    return recipe, config, c.read(transfer / "policy_inventories.json")[c.PRIMARY], entries


def preflight(transfer, stage):
    c.require(SSD.parent.is_mount() and VAL.is_dir() and REF_PROCESSOR.is_dir() and HF.is_dir(),
              "Workstation paths are unavailable")
    c.verify_files(HERE / "reference", c.manifest(HERE / "reference/SHA256SUMS"))
    c.require(c.sha(REFERENCE_ARRAYS) == ARRAYS_SHA, "Original reference target/mask archive differs")
    c.require(c.sha(reference.BASE) == c.BASE_SHA, "Workstation released base hash mismatch")
    pre = c.read(HERE / "reference/evaluator/local_preflight.json")
    c.require(c.sha(reference.LEGACY) == pre["legacy_config_sha256"]
              and c.sha(reference.REF) == pre["reference_config_sha256"], "Historical evaluator configs changed")
    c.require(reference.source_hashes() == pre["source_sha256"], "Historical workstation XR-1 source changed")
    c.normalizations(c.read(reference.REF)["data"]["params"]["train_datasets"])
    c.verify_files(VAL, pre["validation_json_sha256"])
    names = {path.relative_to(VAL).as_posix() for path in VAL.rglob("*.json")}
    c.require(names == set(pre["validation_json_sha256"]) and len(names) == 34, "Frozen validation inventory differs")
    selection(stage)
    result = prepared_transfer(transfer)
    print(f"XR1_TCP_WORKSTATION_INPUTS=PASS stage={stage} sealed_test_opened=false", flush=True)
    return result


REF_PROCESSOR = reference.WORK / "processor/processor/Qwen3-VL-4B-Instruct"


def prepare_windows(stage, train_cfg):
    """Retain the archived persistent worker's prompt, image, mask and seed path."""
    import torch
    from transformers import AutoProcessor
    from mibot.data.datasets.doosan_json_dataset import DoosanValidationDataset
    from mibot.data.collate import custom_collate
    from mibot.utils.io import denormalize_action

    chosen = selection(stage)
    train_data = copy.deepcopy(train_cfg)
    train_data.pop("motion_focus_plan_dir", None)
    train_data.update(paths=[str(VAL)], batch_size=1, num_workers=0, deterministic_replay=False)
    dataset = DoosanValidationDataset({"max_steps": 1, "train_datasets": train_data})
    c.require(len(dataset) == chosen["validation_frame_count"], "Validation frame index mapping changed")

    class LocalProcessor:
        @staticmethod
        def from_pretrained(identifier, *args, **kwargs):
            c.require(identifier == "Qwen/Qwen3-VL-4B-Instruct", "Unexpected historical processor")
            return AutoProcessor.from_pretrained(str(REF_PROCESSOR), *args, local_files_only=True, **kwargs)

    previous = custom_collate.AutoProcessor
    try:
        custom_collate.AutoProcessor = LocalProcessor
        collator = custom_collate.CustomCollate(strict_samples=True, expected_views=2)
    finally:
        custom_collate.AutoProcessor = previous
    prepared, cached = [], {}
    for window in chosen["windows"]:
        index = int(window["sample_index"])
        row = dataset.samples[index]
        c.require(Path(row["file"]).relative_to(VAL).as_posix() == window["episode_relative"]
                  and row["frame_index"] == window["frame_index"], "Frozen sample index drift")
        key = (index, int(window["prompt_seed"]))
        if key not in cached:
            random.seed(key[1])
            sample = dataset[index]
            messages = sample["messages"][:2]
            c.require(len(messages) == 2 and messages[1]["role"] == "assistant", "Invalid frozen inference prompt")
            for message in messages:
                for part in message["content"]:
                    if part["type"] == "text":
                        c.require(not any(token in part["text"] for token in ("<a_", "<score>", "<state>")),
                                  "Teacher-forced tokens in inference prompt")
            batch = dict(collator.processor.apply_chat_template(
                [messages], tokenize=True, return_dict=True, return_tensors="pt", padding=True,
                images_kwargs={"do_resize": False}))
            batch["state"] = sample["state"].unsqueeze(0)
            batch["action"] = torch.zeros_like(sample["action"]).unsqueeze(0)
            batch["action_mask"] = torch.zeros_like(batch["action"], dtype=torch.int32)
            batch["action_mask"][..., :7] = 1
            c.require(batch["action"].shape == (1, 30, 60) and batch["state"].shape == (1, 1, 60)
                      and batch["image_grid_thw"].shape[0] == 2, "Historical inference input shapes differ")
            token = hashlib.sha256(batch["input_ids"].numpy().tobytes()).hexdigest()
            pixel = hashlib.sha256(batch["pixel_values"].numpy().tobytes()).hexdigest()
            target = denormalize_action(sample["action"].numpy(), dataset.mean, dataset.std).astype(np.float64)
            mask = sample["action_mask"].numpy().astype(bool)
            cached[key] = (batch, token, pixel, target, mask, sample["action"].numpy())
        prepared.append((window, *cached[key]))
    if stage == "val476":
        refs = c.read(HERE / "reference/evaluator/muon48_metrics.json")
        with np.load(REFERENCE_ARRAYS, allow_pickle=False) as arrays:
            target_ref, mask_ref = arrays["muon48_target_physical"], arrays["muon48_action_mask"]
            for i, ((w, _, token, pixel, target, mask, _), ref) in enumerate(zip(prepared, refs, strict=True)):
                c.require(w["seed"] == ref["seed"] and w["sample_index"] == ref["sample_index"]
                          and w["frame_index"] == ref["frame_index"] and w["suite"] == ref["suite"]
                          and w["episode_relative"] == ref["episode"]
                          and token == ref["input_token_sha256"] and pixel == ref["input_pixel_sha256"]
                          and np.array_equal(mask, mask_ref[i].astype(bool))
                          and np.allclose(target, target_ref[i], rtol=0, atol=1e-8),
                          f"Historical token/pixel, seed, target or mask parity failed at window {i+1}")
    print(f"XR1_TCP_PREPARED={len(prepared)} stage={stage}", flush=True)
    return prepared, dataset.mean, dataset.std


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


def worker(transfer, stage, plan_path):
    import mibot
    import mibot.utils
    from mibot.utils.tcp_expanded_checkpoint import PersistentExpandedRestore, binding, validate_checkpoint
    from mibot.utils.tcp_expanded_policy import inventories
    plan_path = c.verify_sidecar(plan_path)
    c.require(plan_path.parent.parent.parent == RESULTS.resolve(), "Use a plan issued by the isolated driver")
    # Preserve the archived workstation data/model implementations. The new
    # checkpoint adapter resolves from this checkout when absent there.
    historical = reference.SOURCE / "mibot"
    mibot.__path__.insert(0, str(historical))
    mibot.utils.__path__.insert(0, str(historical / "utils"))
    import torch
    from transformers.utils.hub import cached_file
    from mibot.models.VLA.XR1 import xr1
    from mibot.utils.io import denormalize_action

    plan = c.read(plan_path)
    root = plan_path.parent
    recipe = c.read(transfer / "recipe.json")
    config = c.read(transfer / "effective_config.json")
    model_cfg = dict(config["model"]["params"]["model"])
    c.require(model_cfg.pop("type") == "xr1", "Unexpected candidate architecture")
    report = c.read(transfer / "policy_inventories.json")[c.PRIMARY]
    expected = binding(recipe, report, c.sha(transfer / "effective_config.json"))
    path = Path(cached_file("Qwen/Qwen3-VL-4B-Instruct", "config.json", local_files_only=True))
    c.require(c.digest({"config.json": c.sha(path)}) == expected["architecture_sha256"], "Qwen architecture bytes changed")
    c.require(torch.cuda.device_count() == 1 and gpu_guard(plan["gpu"], own_pid=os.getpid(), min_free=16384)
              == os.getenv("CUDA_VISIBLE_DEVICES"), "Persistent worker did not bind one independent GPU")
    torch.set_num_threads(4)
    prepared, mean, std = prepare_windows(stage, config["data"]["params"]["train_datasets"])

    def base_factory(meta):
        c.require(meta["base_sha256"] == c.BASE_SHA, "Wrong base checkpoint")
        model = xr1(**model_cfg)
        c.require(model.num_steps == 5 and model.action_shape == (30, 60), "Inference horizon or flow steps changed")
        base = torch.load(reference.BASE, map_location="cpu", mmap=True, weights_only=True)
        c.require(set(base) == {"module"}, "Released base state schema changed")
        model.load_state_dict({k.removeprefix("model."): v for k, v in base["module"].items()}, strict=True)
        return model

    adapter = PersistentExpandedRestore(base_factory, "cuda:0", inventories)

    def restore(entry):
        gpu_guard(plan["gpu"], own_pid=os.getpid(), min_free=0)
        path = c.verify_sidecar(transfer / entry["file"], root / f"{entry['label']}.checkpoint.sha256")
        checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        c.require(validate_checkpoint(checkpoint, expected, report, inspect_optimizer=False) == entry["step"],
                  "Candidate checkpoint global step mismatch")
        return adapter.switch(checkpoint, expected, report)

    def outputs_for(entry, indices):
        model = restore(entry)
        return [predict(model, prepared[i][0], prepared[i][1])[0] for i in indices]

    indices = np.linspace(0, len(prepared)-1, 6, dtype=int).tolist()
    a, b = plan["parity"]
    # A reset then cold B, followed by hot A→B→A. No historical checkpoint runs.
    cold_a = outputs_for(a, indices)
    adapter.reset()
    cold_b = outputs_for(b, indices)
    hot_a, hot_b, back_a = (outputs_for(entry, indices) for entry in (a, b, a))
    for cold, warm in ((cold_a, hot_a), (cold_b, hot_b), (cold_a, back_a)):
        c.require(all(np.array_equal(x, y) for x, y in zip(cold, warm, strict=True)), "Persistent A-B-A output parity failed")
    c.exclusive_json(root / "parity.json", dict(gpu=plan["gpu"], windows=indices, checkpoint_a=a["sha256"],
                                                checkpoint_b=b["sha256"], exact=True, stage=stage))
    for entry in plan["entries"]:
        out = root / entry["label"]
        out.mkdir(exist_ok=False)
        model = restore(entry)
        results = []
        preds, targets, masks, hashes = [], [], [], {}
        for i, (window, batch, token, pixel, truth, mask, gnorm) in enumerate(prepared, 1):
            if i % 32 == 1:
                gpu_guard(plan["gpu"], own_pid=os.getpid(), min_free=0)
            pnorm, elapsed = predict(model, window, batch)
            pred = denormalize_action(pnorm, mean, std).astype(np.float64)
            moving = mask[:, 0]
            delta = pred[moving, :7] - truth[moving, :7]
            grip = mask[:, 6]
            row = dict(window, input_token_sha256=token, input_pixel_sha256=pixel, latency_seconds=elapsed,
                       first5_normalized_motion_mae=float(np.abs(pnorm[:5, :6] - gnorm[:5, :6]).mean()),
                       first5_translation_error_mm=float(np.linalg.norm(delta[:5, :3], axis=1).mean()*1000),
                       first5_rotation_error_deg=float(np.linalg.norm(delta[:5, 3:6], axis=1).mean()*180/np.pi),
                       net_translation_error_mm=float(np.linalg.norm(delta[:, :3].sum(0))*1000),
                       false_open_action_count=int(np.sum((pred[moving, 6] >= 0.5) & (truth[moving, 6] < 0.5))),
                       gripper_mask_false_open_action_count=int(np.sum(
                           (pred[grip, 6] >= 0.5) & (truth[grip, 6] < 0.5))),
                       trajectory=row_metrics(pred, truth, mask))
            results.append(row)
            path = out / f"window_{i:02d}.npz"
            np.savez_compressed(path, prediction_normalized=pnorm, target_normalized=gnorm,
                                prediction_physical=pred, target_physical=truth, action_mask=mask,
                                sample_index=window["sample_index"], seed=window["seed"])
            hashes[path.name] = c.sha(path)
            preds.append(pred)
            targets.append(truth)
            masks.append(mask)
        c.exclusive_json(out / "metrics.json", dict(model=entry["label"], windows=results))
        write_report(out, entry["label"], calculate(
            entry["label"], np.stack(preds), np.stack(targets), np.stack(masks), selection(stage)["windows"]))
        c.exclusive_json(out / "audit.json", dict(stage=stage, new_checkpoint_sha256=entry["sha256"],
                          windows=len(prepared), sealed_test_opened=False, historical_input_parity=stage == "val476",
                          metrics_sha256=c.sha(out / "metrics.json"), prediction_sha256=hashes,
                          trajectory_summary_sha256=c.sha(out / f"{entry['label']}_trajectory_summary.json"),
                          peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved()))
        c.write_sidecar(out / "audit.json")
        print(f"EVALUATION_AUDIT=PASS {entry['label']} {stage}", flush=True)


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
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, HF_HOME=str(HF), HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                   MAX_LENGTH="12288", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
        for key in ("XR1_DOOSAN_ZIP_CACHE_ROOT", "XR1_DOOSAN_OFFLINE_FRAME_ROOT", "HF_HUB_CACHE",
                    "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
            env.pop(key, None)
        with (root / "worker.log").open("x") as stream:
            children.append(subprocess.Popen(
                [sys.executable, "-B", str(Path(__file__).resolve()), "worker", str(transfer), stage, str(file)],
                env=env, stdout=stream, stderr=subprocess.STDOUT))
    status = [proc.wait() for proc in children]
    c.require(status == [0, 0], f"Persistent worker failed, inspect immutable result staging: {status}")
    summary = []
    if stage == "val476":
        with (HERE / "reference/results/checkpoint_comparison.csv").open(newline="") as stream:
            summary.extend(dict(row, evidence="saved_historical_validation") for row in csv.DictReader(stream))
    for i, entry in enumerate(entries):
        result = out / f"gpu-{gpu_ids[i%2]}" / entry["label"]
        audit = c.read(c.verify_sidecar(result / "audit.json"))
        c.verify_files(result, audit["prediction_sha256"] | {
            "metrics.json": audit["metrics_sha256"],
            f"{entry['label']}_trajectory_summary.json": audit["trajectory_summary_sha256"],
        })
        c.require(audit["new_checkpoint_sha256"] == entry["sha256"], "Final candidate receipt mismatch")
        rows = c.read(result / "metrics.json")["windows"]
        trajectory = c.read(result / f"{entry['label']}_trajectory_summary.json")
        summary.append(dict(model=entry["label"], step=entry["step"], evidence=f"new_{stage}",
                            **{key: float(np.mean([row[key] for row in rows])) for key in (
                              "first5_normalized_motion_mae", "first5_translation_error_mm",
                              "first5_rotation_error_deg", "net_translation_error_mm")},
                            false_open_action_count=sum(row["false_open_action_count"] for row in rows),
                            **reference.extended(trajectory)))
    fields = list(dict.fromkeys(key for row in summary for key in row))
    with (out / "comparison.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    c.write_sidecar(out / "comparison.csv")
    c.exclusive_json(out / "evaluation_receipt.json", dict(stage=stage, cuda_workers=2, parity="exact_A_B_A",
                     candidates=len(entries), historical_checkpoint_runs=0, sealed_test_opened=False,
                     comparison_sha256=c.sha(out / "comparison.csv")))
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
