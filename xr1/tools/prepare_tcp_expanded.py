#!/usr/bin/env python3
"""Read-only input qualification and exclusive output receipts for this TCP run."""
from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mibot.utils import tcp_expanded_contract as c

LOCAL = Path("/home/horus/robotics_thesis/xr1_claix")
DECEMBER_EVIDENCE = LOCAL / "logs/joint_action/20261211_jaipJC0s/evidence"
HIST_CK = "trials/motion_muon_l1/checkpoints/motion-048000.ckpt"
CACHE_MANIFEST_SHA = "aabf3cae952aaf36fca827bf9d85c3df8430bbfc2aa8348b2feada797ddcff25"
SEMANTICS = dict(action="consecutive_base_xyz_m_spatial_rotvec_rad_absolute_binary_gripper_v1",
                 active_channels=[0, 1, 2, 3, 4, 5, 6], state="original_force_free_19_of_60",
                 state_shape=[1, 60], action_shape=[30, 60], inference_flow_steps=5,
                 camera_order=["external_camera_2", "tcp_camera"], precision="bf16-mixed")


def git(root, *args):
    return subprocess.check_output(["git", "--no-optional-locks", "-C", str(root), *args])


def verify_source(december=None):
    root = c.SOURCE_ROOT
    if not (root / ".git").exists():
        # Transferred snapshots must verify against the checksum file generated after review.
        files = c.package_files()
        c.require(files == c.manifest(c.KIT / "PACKAGE.sha256"),
                  "Transferred source snapshot differs from the reviewed local package")
        c.verify_files(c.KIT / "reference", c.manifest(c.KIT / "reference/SHA256SUMS"))
        return {"source_snapshot": "package", "source_sha256": c.digest(files)}
    c.require(git(root, "rev-parse", "HEAD").decode().strip() == c.PARENT, "Wrong Muon48 parent")
    c.require(git(root, "rev-parse", c.DECEMBER + "^").decode().strip() == c.PARENT,
              "December source is not a direct descendant of the parent")
    histories = c.KIT / "historical"
    for name, checksum in c.manifest(histories / "source_sha256.txt").items():
        c.require(hashlib.sha256(git(root, "show", f"{c.PARENT}:{name}")).hexdigest() == checksum,
                  f"Historical Git blob drift: {name}")
    diffs = git(root, "diff", "--name-only", c.PARENT, "--").decode().splitlines()
    c.require(set(diffs) <= {"xr1/mibot/models/VLA/XR1.py"}, f"Unexpected changes to historical paths: {diffs}")
    source_counts = 0
    if december:
        for name, checksum in c.manifest(december / "source_sha256.txt").items():
            c.require(c.sha(december / "source_snapshot" / name) == checksum
                      and hashlib.sha256(git(root, "show", f"{c.DECEMBER}:{name}")).hexdigest() == checksum,
                      f"December archived source drift: {name}")
            source_counts += 1
    c.verify_files(c.KIT / "reference", c.manifest(c.KIT / "reference/SHA256SUMS"))
    return dict(parent=c.PARENT, december=c.DECEMBER, archived_december_source_blobs=source_counts,
                verified_historical_blobs=len(c.manifest(histories / "source_sha256.txt")),
                changed_historical_files=diffs, source_sha256=c.digest(c.package_files()))


def train_inventory(train):
    c.require(train.name == "train", "Audit accepts only a train split")
    files = sorted(train.rglob("*.json"))
    c.require(len(files) == 255, "Unexpected train episode count")
    rows, videos, releases = [], {}, []
    still, release_open = 0, 0
    for file in files:
        c.require(file.resolve().is_relative_to(train.resolve()), f"Episode symlink outside train: {file}")
        binding = file.relative_to(train).as_posix()
        raw = file.read_bytes()
        ep = json.loads(raw)
        count = int(ep["num_frames"])
        actions = np.asarray(ep["actions"]["semantic"], dtype=np.float64)
        c.require(actions.shape == (count, 7) and np.isfinite(actions).all(), f"Malformed action data {binding}")
        target = actions[:, 6]
        change = np.flatnonzero(np.diff(target))
        c.require(np.isin(target, [0, 1]).all() and target[0] == 0 and target[-1] == 1
                  and len(change) == 1, f"Original release supervision changed: {binding}")
        # The route builder records release as the first open *action* target.
        release = int(change[0]) + 1
        releases.append(release)
        release_open += int(target.sum())
        still += int(np.count_nonzero(np.all(actions[:-1, :6] == 0, axis=-1)))
        proprio = ep["proprios"]
        for name, width in {"joint_pos": 6, "joint_vel": 6, "tcp_pos": 3, "tcp_rotvec": 3,
                            "gripper": 1}.items():
            arr = np.asarray(proprio[name], dtype=np.float64)
            c.require((arr.shape == (count, width) or width == 1 and arr.shape == (count,))
                      and np.isfinite(arr).all(), f"Malformed force-free state: {binding} {name}")
        sources = []
        c.require(set(ep["videos"]) == set(SEMANTICS["camera_order"]), f"Unexpected cameras: {binding}")
        for camera in SEMANTICS["camera_order"]:
            infos = ep["videos"][camera]
            c.require(len(infos) == 1, f"Camera segments differ: {binding} {camera}")
            info = infos[0]
            key = info["path"]
            c.require(key not in videos, f"Repeated train media identity: {key}")
            videos[key] = (camera, int(info["start"]), count, info.get("crop_bbox"))
            sources.append(key)
        c.require(all(prompt["images"] == ["videos." + camera for camera in SEMANTICS["camera_order"]]
                      for prompt in ep["instruction"]["general"]), f"Training prompt camera ordering differs: {binding}")
        rows.append(dict(episode=binding, frames=count, sha256=hashlib.sha256(raw).hexdigest(),
                         sources=sorted(sources)))
    c.require(c.digest(rows) == c.FROZEN_TRAIN_SHA and sum(r["frames"] for r in rows) == 289703,
              "Training JSON hash/episode inventory mismatch")
    archived = c.read(c.KIT / "historical/train_episode_inventory.json")
    c.require([(row["episode"], row["frames"], row["sha256"]) for row in rows] ==
              [(row["relative_episode"], row["num_frames"], row["sha256"]) for row in archived],
              "Per-episode hashes differ from the independently archived CPU audit")
    return rows, videos, releases, dict(stationary_motion_rows=still, open_target_rows=release_open)


def check_schedule(directory, dataset_rows):
    filename = directory / "sample_global_indices.npy"
    c.require(c.sha(filename) == c.SCHEDULE_SHA, "Original frozen schedule bytes differ")
    config = c.read(directory / "motion_focus_manifest.json")
    report = c.read(directory.parent / "schedule_report.json")
    sampling = config["sampling"]
    c.require(sampling["sample_schedule_sha256"] == c.SCHEDULE_SHA
              and (sampling["samples"], sampling["steps"], sampling["batch_size"]) == (c.STEPS*c.BATCH, c.STEPS, c.BATCH),
              "Schedule manifest does not describe the original batch and horizon")
    c.require(report["mixture"] == dict(c.MIXTURE, release=0.0) and report["motion_only_schedule_sha256"] == c.SCHEDULE_SHA
              and report["route_counts"] == {"natural": 811173, "translation": 115881, "rotation": 115881, "quiet": 115881}
              and report["no_explicit_release_route"] is True and not report["test_used"]
              and not report["validation_used"], "Schedule route provenance differs")
    rows = config["train_episode_records"]
    c.require(len(rows) == len(dataset_rows) == 255 and not config.get("training_dataset_view")
              and not config.get("boundary_trim"), "Historical schedule view changed")
    baseline = c.read(c.SOURCE_ROOT / "xr1/experiments/motion_focus_v1/motion_focus_manifest.json")
    c.require(rows == baseline["train_episode_records"], "Original mask/episode records changed")
    offset, anomalies, ends = 0, 0, []
    for row, observed in zip(rows, dataset_rows, strict=True):
        count = observed["frames"]
        c.require((row["relative_episode"], row["global_offset"], row["num_frames"])
                  == (observed["episode"], offset, count), "Global index/mask contract mismatch")
        invalid = row["invalid_action_indices"]
        c.require(len(invalid) == len(set(invalid)) and count - 1 in invalid
                  and all(0 <= i < count for i in invalid), "Invalid historical mask rows")
        anomalies += len(invalid) - 1
        offset += count
        ends.append(offset - 1)
    values = np.load(filename, allow_pickle=False)
    c.require(values.ndim == 1 and len(values) == c.STEPS * c.BATCH
              and np.issubdtype(values.dtype, np.integer)
              and 0 <= values.min() <= values.max() < offset and not np.isin(values, ends).any()
              and anomalies == 27, "Schedule indexes invalid rows or historical anomalies changed")
    return values, rows


def permutation_identity(values):
    import torch
    from torch.utils.data import DistributedSampler
    from mibot.utils.doosan_replay import RankOffsetSampler

    sampler = DistributedSampler(values, num_replicas=1, rank=0, shuffle=True, seed=42, drop_last=False)
    via_sampler = np.fromiter(RankOffsetSampler(sampler, 0, batch_size=c.BATCH), dtype="<i8", count=len(values))
    reference = torch.randperm(len(values), generator=torch.Generator().manual_seed(42)).numpy()
    c.require(np.array_equal(via_sampler, reference), "Historical DistributedSampler permutation changed")
    return dict(positions_sha256=hashlib.sha256(via_sampler.tobytes()).hexdigest(),
                global_indices_sha256=hashlib.sha256(values[via_sampler].astype("<i8").tobytes()).hexdigest(),
                first_24_dataset_indices=via_sampler[:24].tolist(), torch_version=str(torch.__version__))


def check_cache(videos):
    path = c.CACHE / "media_manifest.jsonl"
    c.require(c.sha(path) == CACHE_MANIFEST_SHA, "Original ZIP cache manifest drift")
    from mibot.data.datasets.doosan_zip_images import _manifest
    entries = _manifest(str(c.CACHE))
    bindings = {}
    for key, (camera, start, count, crop) in videos.items():
        row = entries[key]
        archive = (c.CACHE / row["archive"]).resolve(strict=True)
        sidecar = archive.with_suffix(".metadata.json")
        meta = c.read(sidecar)
        stamp = c.file_stamp(archive)
        c.require(archive.is_relative_to(c.CACHE.resolve()) and row["camera"] == camera and row["crop_bbox"] == crop
                  and start >= 0 and start + count <= int(row["frames"])
                  and meta["schema"] == "doosan-xr1-rgb-png-zip-v1"
                  and meta["original_source_path"] == key and meta["archive_bytes"] == stamp["size"]
                  and meta["frames"] == int(row["frames"]) and meta["crop_bbox"] == row["crop_bbox"],
                  f"Training ZIP cache identity/coverage differs: {archive}")
        c.require(str(archive) not in bindings, f"Two train videos share ZIP {archive}")
        bindings[str(archive)] = dict(archive_stamp=stamp, sidecar_sha256=c.sha(sidecar))
    return bindings


def historical():
    old, source = c.HIST, c.HIST_SOURCE
    receipt = old / "submission_receipt.txt"
    job_file = old / "slurm_job_id.txt"
    c.require(receipt.read_bytes() == (c.KIT / "historical/submission_receipt.txt").read_bytes()
              and (not job_file.exists() or job_file.read_text().strip() == "5888912")
              and (old / "git_commit.txt").read_text().strip() == c.PARENT
              and git(source, "rev-parse", "HEAD").decode().strip() == c.PARENT
              and not git(source, "status", "--porcelain", "--untracked-files=no"), "Historical run/source mismatch")
    stages = c.manifest(c.KIT / "historical/stage3_artifacts.sha256")
    # check_schedule verifies the array and the parent builder reads it again.
    c.verify_files(old, {name: checksum for name, checksum in stages.items()
                         if name != "schedules/natural/sample_global_indices.npy"})
    c.verify_files(source, c.manifest(c.KIT / "historical/source_sha256.txt"))
    script = (old / "train_only.sbatch").read_text()
    log = (old / "logs/training.log").read_text()
    for token in ("23:45:00", "USR1@2700", "STOP_REQUESTED", "run_motion_muon_longrun.py"):
        c.require(token in script, f"Actual submission script missing {token}")
    for token in ("pretrained_only=YES", "motion_70_10_10_10", "nproc_per_node",
                  "LONGRUN_FINAL_RECEIPT", "nccl"):
        if token == "nproc_per_node":
            c.require(token in script, "Historical launch did not use the single-rank torchrun recipe")
        else:
            c.require(token in log, f"Historical training log missing {token}")
    finished = c.read(old / "final_receipt.json")
    c.require(finished["finished_target"] and finished["global_step"] == c.STEPS
              and finished["source_commit"] == c.PARENT, "Historical final receipt mismatch")
    inherited_source = c.INHERITED
    inherited_hash = c.sha(inherited_source)
    c.require(inherited_hash == c.INHERITED_SHA, "Unrecognized inherited config bytes")
    sys.path.insert(0, str(source / "xr1"))
    from unittest.mock import patch
    try:
        # Execute only imports/functions of the hash-verified parent config builder.
        with patch.dict(os.environ, {"XR1_FRESH_RUN_ROOT": str(old)}):
            from tools import run_motion_muon_longrun as upstream
            base = upstream.original.base
            profile = base.PROFILE_NAMES[upstream.MODEL]
            model, data = base.build_model_and_data(c.read(inherited_source), profile, resume_step=0)
    finally:
        sys.path.pop(0)
    reconstructed = dict(model=model.to_dict(), data=data.to_dict())
    params, _ = c.validate_model_data(reconstructed, historical=True)
    c.require(c.digest(params["motion_experiment"]) == c.MUON48_EXPERIMENT_SHA,
              "Historical checkpoint experiment digest cannot be reproduced")
    return reconstructed, log, {"historical_script_sha256": stages["train_only.sbatch"],
                                "training_log_sha256": c.sha(old / "logs/training.log"),
                                "inherited_config_sha256": inherited_hash}


def effective_evidence(reconstructed, log, extra_log=None):
    """Look for a contemporaneous record which binds the effective model/data bytes."""
    if extra_log:
        extra_log = extra_log.resolve(strict=True)
        c.require(extra_log.is_relative_to((c.HIST / "logs").resolve()) and extra_log.is_file(),
                  "Independent evidence must be an existing log in the historical Job5888912 run")
        log += "\n" + extra_log.read_text()
    places = [c.HIST, c.HIST / "logs", c.HIST / "trials/motion_muon_l1"]
    for match in re.finditer(r"(?m)^(?:XR1_)?EFFECTIVE_MODEL_DATA_CONFIG_SHA256=([0-9a-f]{64})\s*$", log):
        names = ("effective_model_data_config.json", "resolved_effective_config.json", "resolved_model_data_config.json")
        for file in (place / name for place in places for name in names):
            if file.is_file() and c.sha(file) == match[1]:
                captured = c.read(file)
                c.require({k: captured[k] for k in ("model", "data")} == reconstructed,
                          "Contemporaneous job config differs from source reconstruction")
                return dict(kind="job_logged_effective_config_sha256", path=str(file), sha256=match[1])
    # Some wrappers may log the raw config they actually opened. This evidence
    # qualifies because the pinned source/script has no runtime override.
    for match in re.finditer(r"(?m)^(?:XR1_)?(?:SOURCE|INHERITED)_CONFIG_SHA256=([0-9a-f]{64})\s*$", log):
        if match[1] == c.INHERITED_SHA:
            return dict(kind="job_logged_source_config_sha256", path=str(c.INHERITED), sha256=match[1])
    return None


def new_effective_config(reconstructed):
    config = copy.deepcopy(reconstructed)
    config["model"]["type"] = c.RUNNER_TYPE
    params = config["model"]["params"]
    params["model"]["async_train"] = c.ASYNC_TRAIN
    del params["motion_experiment"]
    config["trainer"] = c.TRAINER_CONFIG.copy()
    c.validate_model_data(config)
    return config


def historical_optimizer(reconstructed, original):
    import torch
    from mibot.utils.doosan_replay import make_contract, validate_cursor
    from mibot.utils.tcp_expanded_policy import BASE_ROUTING_SHA

    path = c.HIST / HIST_CK
    c.require(c.sha(path) == c.MUON48_SHA, "Original Muon48 checkpoint checksum mismatch")
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    config = saved["xr1_motion_compact"]
    c.require(saved["global_step"] == 48000 and config["routing_sha256"] == BASE_ROUTING_SHA
              and config["experiment_config_sha256"] == c.digest(reconstructed["model"]["params"]["motion_experiment"])
              and set(saved["state_dict"]) == {row["name"] for row in original["rows"]},
              "Original checkpoint disagrees with audited recipe or inventory")
    contract = make_contract(data_horizon=c.STEPS, batch_size=c.BATCH, world_size=1,
                             sampler_seed=c.SEED, num_workers=c.WORKERS)
    c.require(saved["xr1_motion_replay_contract"] == contract, "Original replay contract drift")
    validate_cursor(saved["xr1_motion_replay"], contract, checkpoint_step=48000)
    opt = saved["optimizer_states"][0]
    c.require(len(opt["state"]) == original["tensors"] and saved["lr_schedulers"][0]["last_epoch"] == 48000,
              "Incomplete historical optimizer or scheduler")
    groups = []
    for group in opt["param_groups"]:
        groups.append({k: v for k, v in group.items() if k not in ("params", "step", "initial_lr", "lr")}
                      | {"lr": group["initial_lr"]})
    return groups


def inventory_fixture(config, hf_home):
    import torch
    from torch.distributions import Beta
    from unittest.mock import patch
    from mibot.models.VLA.XR1 import xr1
    from mibot.utils.tcp_expanded_policy import (
        apply_policy, build_optimizer, inventories, optimizer_contract, promote_selected, released_inventories,
    )
    cfg = dict(config["model"]["params"]["model"])
    cfg.pop("type")
    bindings = {}
    architecture = {}
    for name, path in c.processor_file_paths(hf_home).items():
        bindings[str(path)] = architecture[name] = c.sha(path)
    with patch("mibot.models.VLA.XR1.Beta", functools.partial(Beta, validate_args=False)), torch.device("meta"):
        model = xr1(**cfg)
    c.require((model.action_shape, model.state_shape, model.training_repeat, model.num_steps, model.async_train) ==
              ((30, 60), (1, 60), 4, 5, c.ASYNC_TRAIN), "Model shape, training/inference steps or async mode changed")
    reports = inventories(model)
    archived = released_inventories(c.BASE)
    c.require(reports == archived, "Meta model and released inventory differ")
    c.require((reports[c.PRIMARY]["tensors"], reports[c.PRIMARY]["elements"]) == (75, 245234944),
              "Primary trainable counts differ")
    chosen = apply_policy(model, c.PRIMARY)
    promote_selected(model, chosen)
    backend = build_optimizer([("model." + n, p) for n, p in model.named_parameters()], c.PRIMARY, reports[c.PRIMARY])
    return reports, optimizer_contract(backend), architecture, bindings


def loader_fixture(config, permutation, records, releases, output):
    import torch
    import torch.distributed as dist
    from mmengine import Config, DATASETS
    from mibot.data.datamodule.doosan_datamodule import shutdown_loader
    from mibot.utils.doosan_replay import RankOffsetSampler
    from mibot.utils.io import ACTION_EPS

    datamodule = DATASETS.build(Config(config["data"]))
    datamodule.setup("fit")
    dataset = datamodule.train_set
    c.require(len(dataset) == c.STEPS * c.BATCH, "Historical loader fixture horizon mismatch")
    loader = iterator = None
    dist.init_process_group("gloo", init_method=(output / "loader_rendezvous").as_uri(), rank=0, world_size=1)
    try:
        loader = datamodule.train_dataloader()
        sampler = loader.sampler
        c.require(isinstance(sampler, RankOffsetSampler) and sampler.offset == 0
                  and loader.num_workers == c.WORKERS and loader.in_order
                  and next(iter(loader.batch_sampler)) == permutation["first_24_dataset_indices"],
                  "Effective training loader did not preserve ordered batch-24 replay")
        iterator = iter(loader)
        collated = next(iterator)
    finally:
        shutdown_loader(loader, iterator)
        dist.destroy_process_group()
    c.require(tuple(collated["action"].shape) == (c.BATCH, 30, 60)
              and tuple(collated["state"].shape) == (c.BATCH, 1, 60)
              and collated["image_grid_thw"].shape[0] == 2*c.BATCH
              and torch.isfinite(collated["state"]).all()
              and torch.isfinite(collated["action"][collated["action_mask"].bool()]).all(),
              "Bounded real loader batch has invalid shape, views or supervised values")
    indices = []
    # Release, Cartesian anomaly and penultimate anchors from the real schedule.
    for record, release in zip(records, releases, strict=True):
        c.require(record["release_frame"] == release, "Original release frame differs")
    global_index = np.asarray(dataset.samples.indices)
    for label, anchors in (
        ("release", [r["global_offset"] + r["release_frame"] - 2 for r in records]),
        ("xyz_anomaly", [r["global_offset"] + i for r in records
                         for i in r["invalid_action_indices"] if i != r["num_frames"] - 1]),
        ("terminal_window", [r["global_offset"] + r["num_frames"] - 2 for r in records]),
    ):
        hits = np.flatnonzero(np.isin(global_index, anchors))
        c.require(bool(len(hits)), f"No {label} fixture in frozen sampling schedule")
        indices.append(int(hits[0]))
    samples = [dataset[i] for i in indices]
    c.require(not samples[1]["action_mask"][0, :3].any()
              and samples[1]["action_mask"][0, 3:7].all(), "XYZ anomaly altered rotation/gripper supervision")
    release_gripper = samples[0]["action"][:, 6].numpy() * (dataset.std[:, 6] + ACTION_EPS) + dataset.mean[:, 6]
    c.require(set(np.rint(release_gripper[:4]).tolist()) == {0.0, 1.0}
              and samples[0]["action_mask"][:4, 6].all(), "Release window supervision absent")
    c.require(not samples[2]["action_mask"][1, :6].any() and samples[2]["action_mask"][1, 6],
              "Terminal action mask did not preserve the gripper")
    return dict(first_batch_indices=permutation["first_24_dataset_indices"], targeted_dataset_indices=indices,
                batch_samples=c.BATCH, batch_views=2*c.BATCH, packed_tokens=int(collated["input_ids"].shape[1]))


def audit(output, historical_log, hf_home):
    c.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.getenv("SLURM_JOB_ID"),
              "Audit must run in a CLAIX CPU allocation with CUDA disabled")
    c.require(os.getenv("HF_HUB_OFFLINE") == "1" and os.getenv("TRANSFORMERS_OFFLINE") == "1"
              and os.getenv("MAX_LENGTH") == "12288" and os.environ.get("XR1_DOOSAN_ZIP_CACHE_ROOT") == str(c.CACHE),
              "Audit requires the pinned offline/cache environment")
    hf_home = hf_home.resolve(strict=True)
    c.require(Path(os.environ["HF_HOME"]).resolve() == hf_home, "Audit HF_HOME differs from command argument")
    output = output.resolve()
    c.require(output.parent == c.PREPARATIONS.resolve(),
              "Preparation output must be a new direct child of the experiment preparation root")
    output.mkdir(parents=True, exist_ok=False)
    errors = {}
    report = dict(experiment=c.EXPERIMENT, status="BLOCKED", baseline_job=5888912, errors=errors,
                  sealed_test_opened=False, train_only=True)

    def stage(name, function):
        begin = time.monotonic()
        try:
            result = function()
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
            print(f"AUDIT {name}=BLOCKED {errors[name]}", flush=True)
            return None
        print(f"AUDIT {name}=PASS seconds={time.monotonic() - begin:.1f}", flush=True)
        return result

    source = stage("source", verify_source)
    history = stage("historical_launch", historical)
    config = None
    history_async = dict(status="UNRESOLVED", independently_bound=False, evidence=None)
    if history:
        reconstructed, log, report["historical_launch"] = history
        c.exclusive_json(output / "reconstructed_candidate_config.json", reconstructed)
        history_async["inherited_async_train"] = reconstructed["model"]["params"]["model"]["async_train"]
        try:
            evidence = effective_evidence(reconstructed, log, historical_log)
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            history_async["evidence_error"] = str(exc)
        else:
            if evidence:
                history_async.update(status="BOUND", independently_bound=True, evidence=evidence)
        config = stage("new_effective_config", lambda: new_effective_config(reconstructed))
    report["historical_effective_config"] = history_async
    print(f"AUDIT historical_effective_config={history_async['status']} informational", flush=True)
    report["new_async_train"] = c.ASYNC_TRAIN
    local_data = stage("train_json", lambda: train_inventory(c.TRAIN))
    cache = None
    if local_data:
        rows, videos, releases, report["train_motion_coverage"] = local_data
        c.exclusive_json(output / "train_inventory.json", rows)
        schedule = stage("frozen_schedule", lambda: check_schedule(c.SCHEDULE, rows))
        cache = stage("train_cache", lambda: check_cache(videos))
        if cache:
            c.exclusive_json(output / "train_cache.json", cache)
        if schedule:
            values, records = schedule
            permutation = stage("distributed_permutation", lambda: permutation_identity(values))
            report["distributed_permutation"] = permutation
            if config and cache and permutation:
                report["loader_fixture"] = stage("bounded_loader", lambda: loader_fixture(
                    config, permutation, records, releases, output))

    def base_identity():
        stamp = c.file_stamp(c.BASE)
        c.require(c.sha(c.BASE) == c.BASE_SHA and c.file_stamp(c.BASE) == stamp,
                  "Released checkpoint hash mismatch or changed during hashing")
        return stamp

    base_stamp = stage("released_base", base_identity)
    model_result = None
    if config and base_stamp:
        model_result = stage("meta_model_and_optimizer", lambda: inventory_fixture(config, hf_home))
    if model_result:
        reports, opt, architecture, hf_files = model_result
        local = c.read(c.KIT / "historical/released_inventory.json")
        stage("released_inventory_parity", lambda: c.require(local["base_sha256"] == c.BASE_SHA
                                                              and local["policies"] == reports,
                                                              "Local released archive inventory and remote architecture differ"))
        c.exclusive_json(output / "policy_inventories.json", reports)
        c.exclusive_json(output / "optimizer_contract.json", opt)
        from mibot.utils.tcp_expanded_policy import digest
        old_groups = stage("historical_optimizer", lambda: historical_optimizer(reconstructed, reports["last1_original"]))
        if old_groups:
            stage("optimizer_default_parity", lambda: c.require(digest(old_groups) == digest(opt["groups"]),
                                                                "Installed Muon groups differ from Job5888912"))
        row = reports[c.PRIMARY]
        estimated_bytes = row["checkpoint_payload_bytes_estimate"] + 16 * 1024**2
        # 24 numbered saves, one graceful save, plus headroom for staging.
        disk = 28 * estimated_bytes
        storage_keys = ("frozen_bf16_bytes", "trainable_fp32_bytes", "gradients_fp32_bytes",
                        "optimizer_state_tensor_bytes_estimate", "optimizer_temporary_bytes_estimate",
                        "ddp_gradient_bucket_bytes_allowance")
        static = sum(row[k] for k in storage_keys)
        original_static = sum(reports["last1_original"][k] for k in storage_keys)
        report["memory"] = dict(activation_bytes=None, checkpoint_bytes_planning=estimated_bytes,
                                disk_bytes_planning=disk, free_bytes=shutil.disk_usage(output).free,
                                persistent_and_temporary_bytes_estimate=static,
                                estimated_delta_bytes_vs_last1=static-original_static)
        free_run_bytes = stage("run_filesystem", lambda: shutil.disk_usage(c.TRAIN_RUNS).free)
        report["memory"]["free_run_bytes"] = free_run_bytes
        if free_run_bytes is not None:
            stage("disk_budget", lambda: c.require(free_run_bytes >= disk, "Insufficient checkpoint disk budget"))
    suite = c.SOURCE_ROOT / "xr1/tests/run_tcp_expanded_cpu_tests.py"
    for name in ("numpy", "framework"):
        def test():
            path = output / f"tests_{name}.log"
            with path.open("x") as stream:
                subprocess.run([sys.executable, "-B", str(suite), "--suite", name, "--require-full"],
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
        stage(f"tests_{name}", test)
    report["source"] = source
    report["split"] = dict(train=255, val=34, sealed_test=34,
                           held_out_counts_basis="frozen split documentation; held-out JSONs unopened")
    finalized = not errors and all((source, history, config, local_data, cache, report.get("loader_fixture"), model_result))
    report["status"] = "QUALIFIED" if finalized else "BLOCKED"
    c.exclusive_json(output / "audit_report.json", report)
    c.write_sidecar(output / "audit_report.json")
    if not finalized:
        raise RuntimeError(f"No finalized receipt. See {output / 'audit_report.json'}")

    config_path = output / "effective_config.json"
    c.exclusive_json(config_path, config)
    config_hash = c.sha(config_path)
    runtime = {str(c.BASE): c.BASE_SHA,
               str(c.SCHEDULE / "sample_global_indices.npy"): c.SCHEDULE_SHA,
               str(c.SCHEDULE / "motion_focus_manifest.json"):
                   c.manifest(c.KIT / "historical/stage3_artifacts.sha256")["schedules/natural/motion_focus_manifest.json"],
               str(c.CACHE / "media_manifest.jsonl"): CACHE_MANIFEST_SHA, **hf_files}
    recipe = dict(schema="xr1-tcp-expanded-recipe-v1", experiment=c.EXPERIMENT, policy=c.PRIMARY,
                  semantics=SEMANTICS, trajectory=dict(horizons=[3, 5, 8], horizon_weights=[1/3]*3,
                  translation_rotation_weights=[0.5, 0.5], maximum=0.1, ramp_steps=[500, 2000]),
                  precision="bf16-mixed", flow_repeat=4, async_train=c.ASYNC_TRAIN,
                  effective_config_sha256=config_hash,
                  model_architecture_sha256=c.digest({"config.json": architecture["config.json"]}),
                  processor_files_sha256=architecture,
                  optimizer_contract_sha256=c.digest(opt),
                  trajectory_source_sha256=c.sha(c.SOURCE_ROOT / "xr1/mibot/utils/tcp_expanded_loss.py"),
                  schedule_permutation=report["distributed_permutation"], base_sha256=c.BASE_SHA,
                  schedule_sha256=c.SCHEDULE_SHA, language_sha256=c.LANGUAGE_SHA, normalizations=c.NORM,
                  train_inventory_sha256=c.FROZEN_TRAIN_SHA, source_sha256=source["source_sha256"])
    c.exclusive_json(output / "recipe.json", recipe)
    prepared = {p.name: c.sha(p) for p in sorted(output.iterdir()) if p.is_file()}
    receipt = dict(schema=c.RECEIPT_SCHEMA, status="FINALIZED", experiment=c.EXPERIMENT, policy=c.PRIMARY,
                   baseline_job=5888912, parent=c.PARENT, base_sha256=c.BASE_SHA, schedule_sha256=c.SCHEDULE_SHA,
                   normalization_sha256=c.NORM, train_inventory_sha256=c.FROZEN_TRAIN_SHA,
                   resume_qualified=False, sealed_test_opened=False, source_files=c.package_files(),
                   source_sha256=source["source_sha256"], runtime_files=runtime,
                   prepared_files=prepared, historical_effective_config=history_async, hf_home=str(hf_home),
                   released_base_stamp=base_stamp, async_train=c.ASYNC_TRAIN, effective_config_sha256=config_hash,
                   recipe_sha256=c.digest(recipe),
                   cpu_slurm_job_id=int(os.environ["SLURM_JOB_ID"]))
    c.require(receipt["source_sha256"] == c.digest(receipt["source_files"])
              and c.file_stamp(c.BASE) == base_stamp and prepared["effective_config.json"] == config_hash,
              "Source, released base or finalized effective config changed during CPU preparation")
    c.exclusive_json(output / "cpu_receipt.json", receipt)
    c.write_sidecar(output / "cpu_receipt.json")
    c.verify_sidecar(output / "cpu_receipt.json")
    print(f"CPU_RECEIPT_FINALIZED={output / 'cpu_receipt.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    source = sub.add_parser("verify-source")
    source.add_argument("--december-evidence", type=Path)
    audit_cli = sub.add_parser("audit")
    audit_cli.add_argument("--output", type=Path, required=True)
    audit_cli.add_argument("--historical-log", type=Path)
    audit_cli.add_argument("--hf-home", type=Path, required=True)
    validate = sub.add_parser("validate-only")
    validate.add_argument("--receipt", type=Path, required=True)
    validate.add_argument("--checkpoint", type=Path, help="Verify full state for analysis, with no resume authorization")
    args = parser.parse_args()
    if args.command == "verify-source":
        default = DECEMBER_EVIDENCE if DECEMBER_EVIDENCE.is_dir() else None
        print("SOURCE_VERIFIED", verify_source(args.december_evidence or default), flush=True)
    elif args.command == "validate-only":
        receipt = c.validate_receipt(args.receipt)
        print("CPU_RECEIPT_VALIDATED", receipt["source_sha256"], flush=True)
        if args.checkpoint:
            import torch
            from mibot.utils.tcp_expanded_checkpoint import binding, validate_checkpoint

            path = args.checkpoint.resolve(strict=True)
            c.require(path.parent.name == "checkpoints" and path.parent.parent.parent == c.TRAIN_RUNS.resolve(),
                      "Checkpoint must belong to this isolated experiment")
            if path.name.endswith("-graceful.ckpt"):
                c.verify_sidecar(path)
            directory = args.receipt.parent
            report = c.read(directory / "policy_inventories.json")[c.PRIMARY]
            expected = binding(c.read(directory / "recipe.json"), report, c.sha(directory / "effective_config.json"))
            saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
            step = validate_checkpoint(saved, expected, report)
            print(f"CHECKPOINT_FULL_STATE_VALIDATED step={step} resume_qualified=false", flush=True)
    else:
        audit(args.output, args.historical_log, args.hf_home)


if __name__ == "__main__":
    main()
