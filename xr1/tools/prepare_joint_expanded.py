#!/usr/bin/env python3
"""Prepare and qualify one fresh joint-output XR-1 run."""
from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mibot.utils import joint_expanded_contract as c
from mibot.utils import tcp_expanded_contract as upstream
from mibot.utils.doosan_action_contract import array_f32, array_sha, write_json
from mibot.utils.doosan_joint_validity import NOMINAL_PERIOD, Reason, read_episode
from mibot.utils.joint_converter import GRIPPER_HORIZON, WORKSTATION_REPO, export, import_workstation, load_policy, policy_template
from mibot.utils.joint_expanded_audit import compute_statistics, scan_train
from mibot.utils.joint_expanded_schedule import MANIFEST_SHA, ROUTE_COUNTS, eligibility, make_proposal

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
    c.require(c.sha(path) == c.CACHE_MANIFEST_SHA, "Original ZIP cache manifest drift")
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


def inventory_fixture(config, hf_home, preview_action):
    import torch
    from torch.distributions import Beta
    from unittest.mock import patch
    from mibot.models import MIMODEL
    from mibot.models.runner.doosan_joint_expanded_runner import DoosanJointExpandedRunner
    from mibot.models.VLA.XR1_joint import xr1_joint_expanded
    from mibot.utils.tcp_expanded_policy import (
        apply_policy, build_optimizer, inventories, ordered_optimizer_contract, promote_selected, released_inventories,
    )
    cfg = dict(config["model"]["params"]["model"])
    cfg["action_contract"] = preview_action
    c.require(MIMODEL.get(cfg["type"]) is xr1_joint_expanded
              and MIMODEL.get(config["model"]["type"]) is DoosanJointExpandedRunner, "Joint model registry changed")
    bindings = {}
    architecture = {}
    for name, path in c.processor_file_paths(hf_home).items():
        bindings[str(path)] = architecture[name] = c.sha(path)
    with patch("mibot.models.VLA.XR1.Beta", functools.partial(Beta, validate_args=False)), torch.device("meta"):
        model = MIMODEL.build(cfg)
    c.require((model.action_shape, model.state_shape, model.training_repeat, model.num_steps, model.async_train) ==
              ((30, 60), (1, 60), 4, 5, c.ASYNC_TRAIN), "Model shape, training/inference steps or async mode changed")
    reports = inventories(model)
    archived = released_inventories(c.BASE)
    c.require(reports == archived, "Meta model and released inventory differ")
    c.require((reports[c.PRIMARY]["tensors"], reports[c.PRIMARY]["elements"]) == (75, 245234944),
              "Primary trainable counts differ")
    chosen = apply_policy(model, c.PRIMARY)
    promote_selected(model, chosen)
    named = [("model." + n, p) for n, p in model.named_parameters()]
    backend = build_optimizer(named, c.PRIMARY, reports[c.PRIMARY])
    return reports, ordered_optimizer_contract(backend, named), architecture, bindings


def build_config(audit_dir, schedule_path, arrays, action=None):
    c.require(c.sha(c.INHERITED) == c.INHERITED_SHA, "Original inherited config bytes differ")
    inherited = c.read(c.INHERITED)
    cfg = {key: inherited[key] for key in ("model", "data")}
    cfg["model"]["type"] = c.RUNNER_TYPE
    params = cfg["model"]["params"]
    model = params["model"]
    datamodule = cfg["data"]["params"]
    data = datamodule["train_datasets"]
    upstream.normalizations(data)
    c.require(model["type"] == "xr1" and params["pretrained"] == str(c.BASE)
              and data["paths"] == [str(c.TRAIN)] and data["use_wrench"] is False
              and model["freq_coefficient"] == 1 and model["freq_excluded_dims"] == [17, 18, 19],
              "Original train model or dataset settings differ")
    model.update(type=c.MODEL_TYPE, async_train=False, motion_focus_loss=c.MOTION,
                 freq_excluded_dims=[6, 17, 18, 19])
    for key in ("optimizer", "scheduler", "motion_experiment"):
        params.pop(key, None)
    params["compact_fp32"] = dict(
        data_horizon=c.STEPS, world_size=1, batch_size=c.BATCH, sampler_seed=c.SEED, num_workers=c.WORKERS,
        resume_step=0, accumulate_grad_batches=1, last_n=1, rollback_commit=c.ROLLBACK,
        pretrained_sha256=c.BASE_SHA, language_sha256=c.LANGUAGE_SHA,
    )
    cfg["data"]["type"] = c.DATA_TYPE
    cfg["trainer"] = c.TRAINER_CONFIG.copy()
    datamodule["max_steps"] = c.STEPS
    data.pop("motion_focus_plan_dir", None)
    data.update(batch_size=c.BATCH, sampler_seed=c.SEED, num_workers=c.WORKERS, deterministic_replay=True,
                resume_step=0, persistent_workers=True, prefetch_factor=2, in_order=True, pin_memory=False,
                zip_integrity_policy="immutable", worker_timeout=600, action_representation=c.REPRESENTATION,
                joint_audit_dir=str(audit_dir), joint_schedule_path=str(schedule_path))
    for key, array in arrays.items():
        data[key] = array.tolist()
    if action is not None:
        model["action_contract"] = data["joint_action_contract"] = action
        c.validate_model_data(cfg)
    return cfg


def read_state(inherited_path):
    c.require(c.sha(inherited_path) == c.INHERITED_SHA, "Original state config checksum differs")
    data = c.read(inherited_path)["data"]["params"]["train_datasets"]
    upstream.normalizations(data)
    return {key: array_f32(data[key]) for key in ("q01", "q99")}


def route_proposal(train, plan, validity, directory, source_schedule):
    # The original algorithm yields route positions and actual eligible TCP pools.
    # An observer leaves the builder's default command and output bytes intact.
    source = c.HISTORICAL_BUILDER.read_bytes()
    archived_source = source.replace(
        b"def build(source_manifest, train, out, *, observe_routes=None):",
        b"def build(source_manifest, train, out):",
    ).replace(b"    if observe_routes is not None:\n        observe_routes(natural, groups, pools, selected_positions[:used])\n", b"")
    archived_sha = hashlib.sha256(archived_source).hexdigest()
    c.require(archived_sha == "7beccc1e9c5541018a679c7be9ce7978b6e3a8aa52ced91e8da80a67ad4ae6b2",
              "Historical sampler differs beyond the read-only route observer")
    spec = importlib.util.spec_from_file_location("xr1_original_route_builder", c.HISTORICAL_BUILDER)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    provenance = {}

    def observe(natural, groups, pools, positions):
        provenance.update(natural=natural, groups=groups, pools=pools, selected_positions=positions)

    rebuilt = directory / "historical_sampler_reproduction"
    builder.build(c.HISTORICAL_MASK, train, rebuilt, observe_routes=observe)
    reference = rebuilt / "natural"
    exact = (c.sha(reference / "sample_global_indices.npy") == c.SCHEDULE_SHA
             and c.sha(reference / "motion_focus_manifest.json") == MANIFEST_SHA
             and (reference / "sample_global_indices.npy").read_bytes()
                 == (source_schedule / "sample_global_indices.npy").read_bytes())
    c.require(exact, "Historical route replay differed. Review the rebuilt array and manifest in "
              f"{reference} before proceeding; no candidate was generated.")
    values, roles, proposal = make_proposal(plan.indices, validity.observation & validity.joint,
                                            **provenance, reproduced_exact=exact)
    arrays = {"candidate_indices": values, "historical_route_ids": roles}
    for key, array in arrays.items():
        np.save(directory / f"{key}.npy", array, allow_pickle=False)
    proposal.update(candidate_sha256=c.sha(directory / "candidate_indices.npy"),
                    slot_routes_sha256=c.sha(directory / "historical_route_ids.npy"),
                    route_id_encoding=list(ROUTE_COUNTS),
                    historical_rebuilt_array_sha256=c.sha(reference / "sample_global_indices.npy"),
                    historical_rebuilt_manifest_sha256=c.sha(reference / "motion_focus_manifest.json"),
                    observed_builder_sha256=c.sha(c.HISTORICAL_BUILDER), historical_builder_sha256=archived_sha,
                    original_schedule_sha256=c.SCHEDULE_SHA,
                    historical_rebuilt_report=c.read(rebuilt / "schedule_report.json"))
    shutil.rmtree(rebuilt)
    write_json(directory / "schedule_proposal.json", proposal)
    return proposal, values


def audit_train(train, schedule, output, policy, *, source_sha=None, converter_sha=None, policy_sha=None,
                converter_provenance=None):
    plan = c.original_schedule(schedule)
    validity, anomalies, episodes, media, inventory, distributions = scan_train(train, plan.records, policy)
    c.require(c.digest(inventory) == c.FROZEN_TRAIN_SHA, "Train byte and cache source inventory changed")
    coverage = eligibility(validity, plan, anomalies)
    c.require(len(anomalies) == 27 and coverage["natural_candidates"] == plan.rows - len(plan.records),
              "Train population or original XYZ anomaly count differs")
    np.savez_compressed(output / "validity.npz", **vars(validity))
    anomaly_sha = write_json(output / "anomalies.json", anomalies)
    episodes_sha = write_json(output / "episodes.json", episodes)
    inventory_sha = write_json(output / "train_inventory.json", inventory)
    proposal = None
    if coverage["unusable_draws"]:
        proposal, indices = route_proposal(train, plan, validity, output, schedule)
    else:
        indices = plan.indices
    audit = dict(schema=c.AUDIT_SCHEMA, status="AUDITED" if policy else "PROVISIONAL_CONVERTER_REVIEW_REQUIRED",
                 qualification_scope="CLAIX_CPU_AUDIT" if source_sha else "LOCAL_TRAIN_SURVEY",
                 train_root=str(train), train_only=True, split_counts=[255, 34, 34],
                 held_out_counts_basis="frozen_split_documentation", sealed_test_opened=False, view="untrimmed",
                 observed_frames=plan.rows, observed_episodes=len(plan.records), coverage=coverage,
                 natural_joint_eligible_anchors=int((validity.observation & validity.joint).sum()),
                 gripper_valid_transitions=int(validity.gripper.sum()),
                 gripper_valid_on_joint_invalid_nonterminal=int(
                     (validity.gripper & ~validity.joint & ((validity.reasons & int(Reason.TERMINAL)) == 0)).sum()),
                 terminal_gripper_rows=int((validity.gripper & ((validity.reasons & int(Reason.TERMINAL)) != 0)).sum()),
                 initial_exact_stationary_transitions=sum(e["initial_exact_stationary_transitions"] for e in episodes),
                 exact_stationary_transitions=sum(e["exact_stationary_transitions"] for e in episodes),
                 retained_post_release_observations=sum(e["post_release_observation_rows"] or 0 for e in episodes),
                 source_index_discontinuities=sum(len(e["source_index_discontinuities"]) for e in episodes),
                 source_review_row_counts={key: sum(e[key] for e in episodes) for key in
                                           ("next_source_index_pairs", "binary_gripper_observation_rows",
                                            "binary_original_gripper_labels", "gripper_visible_target_rows",
                                            "gripper_visible_target_matches", "source_only_gripper_labels")},
                 episodes_with_timestamp_candidates=sum(bool(e["timestamp_candidates"]) for e in episodes),
                 episodes_with_one_observed_release=sum(len(e["measured_release_source_rows"]) == 1 for e in episodes),
                 release_labels_at_historical_release=sum(e["original_release_source_row"] in
                                                          e["original_release_label_rows"] for e in episodes),
                 observation_and_target_units=None if policy is None else dict(
                     joint_order=policy["joint_order"], joint_position=policy["joint_unit"],
                     joint_velocity=policy["joint_velocity_unit"], gripper=policy["nonterminal_gripper"]),
                 gripper_horizon=GRIPPER_HORIZON,
                 nominal_period_seconds=NOMINAL_PERIOD, timing=policy["timing"] if policy else "provisional_nominal",
                 nominal_qdot_residual_scope="descriptive_only_no_measured_timestamps_or_alignment_inference",
                 train_joint_distributions=distributions, converter_provenance=converter_provenance,
                 source_sha256=source_sha, converter_sha256=converter_sha, policy_sha256=policy_sha,
                 original_schedule_sha256=c.SCHEDULE_SHA, original_manifest_sha256=MANIFEST_SHA, proposal=proposal,
                 anomalies_sha256=anomaly_sha, episodes_sha256=episodes_sha, inventory_file_sha256=inventory_sha,
                 validity_sha256=c.sha(output / "validity.npz"), routes=ROUTE_COUNTS,
                 historical_async="unresolved_informational")
    write_json(output / "audit.json", audit)
    plan.indices = indices
    return audit, plan, validity, media


def loader_fixture(config, plan, validity, permutation, output):
    import torch
    import torch.distributed as dist
    from mmengine import Config, DATASETS
    import mibot.data.datamodule.doosan_joint_datamodule
    from mibot.data.datamodule.doosan_datamodule import shutdown_loader
    from mibot.data.datasets.doosan_joint_dataset import DoosanJointExpandedDataset, episode_sample_targets
    from mibot.utils.doosan_replay import RankOffsetSampler

    data = Config(config["data"])
    dm = DATASETS.build(data)
    dataset = DoosanJointExpandedDataset.cpu_preview(data["params"], plan, validity)
    dm.train_set = dataset
    c.require(len(dataset) == c.STEPS * c.BATCH, "Joint loader horizon mismatch")
    loader = iterator = None
    with TemporaryDirectory(prefix="loader-", dir=output) as rendezvous:
        uri = (Path(rendezvous) / "gloo").as_uri()
        dist.init_process_group("gloo", init_method=uri, rank=0, world_size=1)
        try:
            loader = dm.train_dataloader()
            sampler = loader.sampler
            c.require(isinstance(sampler, RankOffsetSampler) and sampler.offset == 0
                      and loader.num_workers == c.WORKERS and loader.in_order and loader.persistent_workers
                      and loader.prefetch_factor == 2 and not loader.pin_memory
                      and next(iter(loader.batch_sampler)) == permutation["first_24_dataset_indices"],
                      "Live loader does not preserve ordered batch-24 replay")
            iterator = iter(loader)
            batch = next(iterator)
        finally:
            shutdown_loader(loader, iterator)
            dist.destroy_process_group()
    c.require(tuple(batch["action"].shape) == (c.BATCH, 30, 60)
              and tuple(batch["state"].shape) == (c.BATCH, 1, 60)
              and batch["image_grid_thw"].shape[0] == 2*c.BATCH
              and torch.isfinite(batch["state"]).all() and torch.isfinite(batch["action"]).all()
              and batch["action_mask"][:, 0, :6].all() and not batch["action_mask"][..., 7:].any()
              and torch.all(batch["action"][~batch["action_mask"].bool()] == 0),
              "Real joint collated batch failed shape/finite/mask checks")
    checked = {}
    anchor_positions = {}
    for key in ("terminal", "release", "anomaly_approach"):
        for record in plan.records.values():
            n, offset = record["num_frames"], record["global_offset"]
            if key == "terminal":
                frames = [n - 2]
            elif key == "release":
                frames = [max(0, record["release_frame"] - 2)]
            else:
                frames = [max(0, f - 2) for f in record["invalid_action_indices"] if f != n - 1]
            for frame in frames:
                if validity.observation[offset + frame] and validity.joint[offset + frame]:
                    anchor_positions[offset + frame] = record["relative_episode"]
            hits = np.flatnonzero(np.isin(plan.indices, list(anchor_positions))) if anchor_positions else []
            if len(hits):
                position = int(hits[0])
                break
        else:
            c.require(key == "anomaly_approach", f"No valid real-loader sample for {key}")
            checked[key] = {"status": "NO_USABLE_REPRESENTATIVE"}
            continue
        sample = dataset[position]
        lookup = dataset.samples[position]
        record = dataset._record(lookup["file"])
        frame = lookup["frame_index"]
        episode = read_episode(c.TRAIN, record)
        target, mask = episode_sample_targets(episode, frame, record["num_frames"] - 1, validity.slice(record),
                                               terminal_gripper=True)
        measured = np.asarray(episode["proprios"]["joint_pos"])
        c.require(np.allclose(target[0, :6], measured[frame + 1] - measured[frame], rtol=0, atol=1e-14)
                  and np.array_equal(sample["action_mask"].numpy(), mask), f"Real joint target mismatch {key}")
        if key == "terminal":
            c.require(mask[1, 6] and not mask[1, :6].any() and not mask[2:].any(),
                      "Terminal horizon row needs only verified source gripper supervision")
        if key == "release":
            c.require(set(target[mask[:, 6], 6]) == {0, 1}, "Original release labels disappeared")
        if key == "anomaly_approach":
            refs = np.asarray(episode["xr1_export"]["reference_indices"])
            gap = int(np.flatnonzero(np.diff(refs[frame:frame + 31]) != 1)[0])
            c.require(not mask[gap:, :6].any() and mask[gap, 6] and not mask[gap + 1:, 6].any(),
                      "Reference gap changed supervised joint or gripper horizon")
        checked[key] = dict(position=position, episode=record["relative_episode"], frame=frame)
        anchor_positions.clear()
    return dict(batch_samples=c.BATCH, batch_views=2*c.BATCH, packed_tokens=int(batch["input_ids"].shape[1]),
                audited_samples=checked, first_batch_indices=permutation["first_24_dataset_indices"])


def verify_environment():
    c.require(c.SOURCE_ROOT == c.STAGED.resolve() and os.getenv("SLURM_JOB_ID")
              and os.getenv("CUDA_VISIBLE_DEVICES") == "" and os.getenv("HF_HUB_OFFLINE") == "1"
              and os.getenv("TRANSFORMERS_OFFLINE") == "1" and os.getenv("MAX_LENGTH") == "12288"
              and os.getenv("XR1_DOOSAN_ZIP_CACHE_ROOT") == str(c.CACHE),
              "Use the staged source in the offline CLAIX CPU allocation")
    return Path(os.environ["HF_HOME"]).resolve(strict=True)


def qualify(args):
    output = args.output.resolve()
    c.require(output.parent == c.PREPARATIONS.resolve(), "Use a fresh direct child of the joint preparation root")
    hf_home = verify_environment()
    files = c.verify_source(c.SOURCE_ROOT, args.source_sha256)
    policy, proof = load_policy(args.converter, args.converter_sha256, args.policy, args.policy_sha256, MANIFEST_SHA)
    output.mkdir(exist_ok=False)
    audit, plan, validity, media = audit_train(c.TRAIN, c.SCHEDULE, output, policy,
                                             source_sha=args.source_sha256, converter_sha=args.converter_sha256,
                                             policy_sha=args.policy_sha256,
                                             converter_provenance=proof.get("provenance", "raw_git_object_proof"))
    state = read_state(c.INHERITED)
    statistics = compute_statistics(c.TRAIN, plan, validity, state, output)
    c.require(not statistics["issues"], f"Review pathological statistics in {output / 'statistics.json'}")
    arrays = {key: np.load(output / f"{key}.npy", allow_pickle=False)
              for key in statistics["normalization_sha256"]}
    use_path = output / "candidate_indices.npy" if audit["proposal"] else c.SCHEDULE / "sample_global_indices.npy"
    config = build_config(output, use_path, arrays)
    cache = check_cache(media)
    write_json(output / "train_cache.json", cache)
    base_stamp = c.file_stamp(c.BASE)
    c.require(c.sha(c.BASE) == c.BASE_SHA and c.file_stamp(c.BASE) == base_stamp,
              "Released checkpoint bytes differ or changed during audit")
    # The model inventory probe uses real semantic hashes. Only finalization can
    # authorize the sampled array, which is independently exercised by the loader.
    preview_action = c.action_contract(
        source_sha=args.source_sha256, audit_sha=c.sha(output / "audit.json"),
        stats_sha=c.sha(output / "statistics.json"), schedule_sha=c.SCHEDULE_SHA, policy_sha=args.policy_sha256,
        converter_sha=args.converter_sha256, normalization=statistics["normalization_sha256"], review_sha=None,
    )
    reports, opt, architecture, hf_files = inventory_fixture(config, hf_home, preview_action)
    archived = c.KIT / "historical/released_inventory.json"
    c.require(c.sha(archived) == c.RELEASED_INVENTORY_SHA
              and c.read(archived)["policies"] == reports, "Joint meta policy differs from finalized TCP inventory")
    historical = c.KIT / "historical/muon48_provenance.json"
    c.require(c.sha(historical) == c.MUON48_PROVENANCE_SHA, "Historical Muon optimizer evidence changed")
    historical_groups = [{k: v for k, v in g.items() if k not in ("step", "initial_lr", "lr", "parameter_tensor_count")}
                         | {"lr": g["initial_lr"]} for g in c.read(historical)["checkpoint_optimizer_groups"]]
    c.require(c.digest(historical_groups) == c.digest(opt["groups"]), "Muon48 optimizer group defaults changed")
    write_json(output / "policy_inventories.json", reports)
    write_json(output / "optimizer_contract.json", opt)
    permutation = permutation_identity(plan.indices)
    original_permutation = permutation_identity(c.original_schedule().indices)
    c.require(permutation["positions_sha256"] == original_permutation["positions_sha256"],
              "Epoch-zero position permutation drifted")
    loader = loader_fixture(config, plan, validity, permutation, output)
    suite = c.SOURCE_ROOT / "xr1/tests/run_joint_relative_cpu_tests.py"
    for name in ("numpy", "torch", "framework"):
        with (output / f"tests_{name}.log").open("x") as stream:
            subprocess.run([sys.executable, "-B", str(suite), "--suite", name],
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
    row = reports[c.PRIMARY]
    budget = 28 * (row["checkpoint_payload_bytes_estimate"] + 16 * 1024**2)
    c.require(shutil.disk_usage(c.TRAIN_RUNS).free >= budget, f"Insufficient checkpoint disk capacity ({budget} bytes)")
    write_json(output / "qualification.json", dict(
        schema="xr1-joint-expanded-cpu-qualification-v2", source_sha256=args.source_sha256,
        source_files=files, converter=proof, policy=policy, policy_file_sha256=args.policy_sha256,
        audit_sha256=c.sha(output / "audit.json"), statistics_sha256=c.sha(output / "statistics.json"),
        qualified_files={file.name: c.sha(file) for file in output.iterdir() if file.is_file()},
        original_schedule_permutation=original_permutation, schedule_permutation=permutation, loader=loader,
        hf_home=str(hf_home), hf_files=hf_files, architecture=architecture, base_stamp=base_stamp,
        cpu_slurm_job_id=int(os.environ["SLURM_JOB_ID"]), checkpoint_disk_bytes_planning=budget,
    ))
    c.write_sidecar(output / "qualification.json")
    if audit["proposal"]:
        print(f"SCHEDULE_REVIEW_REQUIRED={output / 'schedule_proposal.json'}", flush=True)
        raise SystemExit(3)
    finalize(output, args.source_sha256)


def schedule_review_context(directory, proposal):
    return dict(schema=c.SCHEDULE_REVIEW_SCHEMA, audit_sha256=c.sha(directory / "audit.json"),
                qualification_sha256=c.sha(directory / "qualification.json"),
                candidate_sha256=proposal["candidate_sha256"],
                proposal_sha256=c.sha(directory / "schedule_proposal.json"), kind=proposal["kind"])


def publish_metadata(path, value):
    if path.exists():
        c.require(c.read(path) == value, f"Existing preparation metadata differs: {path}")
    else:
        c.exclusive_json(path, value)


def finalize(output, source_sha, review=None, review_sha=None):
    output = output.resolve(strict=True)
    c.require(output.parent == c.PREPARATIONS.resolve() and c.SOURCE_ROOT == c.STAGED.resolve(),
              "Use the staged source and isolated preparation directory")
    qualification = c.read(c.verify_sidecar(output / "qualification.json"))
    c.require(qualification["schema"] == "xr1-joint-expanded-cpu-qualification-v2"
              and qualification["source_sha256"] == source_sha
              and c.verify_source(c.SOURCE_ROOT, source_sha) == qualification["source_files"],
              "Finalization requires the immutable qualified audit and source")
    c.verify_files(output, qualification["qualified_files"])
    audit = c.read(output / "audit.json")
    stats = c.read(output / "statistics.json")
    c.require(audit["status"] == "AUDITED" and stats["status"] == "QUALIFIED_POPULATION"
              and not stats["issues"], "The CPU audit is unresolved")
    path = c.SCHEDULE / "sample_global_indices.npy"
    schedule_sha = c.SCHEDULE_SHA
    if audit["proposal"]:
        template = schedule_review_context(output, audit["proposal"])
        schedule_sha = c.validate_schedule_review(review, review_sha, template)
        path = output / "candidate_indices.npy"
        c.require(c.sha(path) == schedule_sha, "Reviewed candidate bytes changed")
        approved = output / "schedule_approval.json"
        if approved.exists():
            c.require(c.sha(approved) == review_sha, "Different schedule review already published")
        else:
            with approved.open("xb") as stream:
                stream.write(review.read_bytes())
        c.require(c.sha(approved) == review_sha, "Published schedule approval was modified")
    else:
        c.require(review is None and review_sha is None and c.sha(path) == schedule_sha,
                  "Original exact schedule requires its canonical bytes")
    arrays = {key: np.load(output / f"{key}.npy", allow_pickle=False) for key in stats["normalization_sha256"]}
    action = c.action_contract(source_sha=source_sha, audit_sha=qualification["audit_sha256"],
                               stats_sha=qualification["statistics_sha256"], schedule_sha=schedule_sha,
                               policy_sha=audit["policy_sha256"], converter_sha=audit["converter_sha256"],
                               normalization=stats["normalization_sha256"], review_sha=review_sha)
    config = build_config(output, path, arrays, action)
    c.runtime_dataset(config["data"]["params"]["train_datasets"])
    publish_metadata(output / "effective_config.json", config)
    config_hash = c.sha(output / "effective_config.json")
    opt = c.read(output / "optimizer_contract.json")
    recipe = dict(schema="xr1-joint-expanded-recipe-v2", experiment=c.EXPERIMENT, policy=c.PRIMARY,
                  action_contract=action, endpoint=c.ENDPOINT, async_train=False, precision="bf16-mixed",
                  flow_repeat=4, inference_steps=5, effective_config_sha256=config_hash,
                  processor_files_sha256=qualification["architecture"],
                  model_architecture_sha256=c.digest({"config.json": qualification["architecture"]["config.json"]}),
                  optimizer_contract_sha256=c.digest(opt), rng="900100+997*global_step+rank",
                  schedule_permutation=qualification["schedule_permutation"], base_sha256=c.BASE_SHA,
                  language_sha256=c.LANGUAGE_SHA, source_sha256=source_sha)
    publish_metadata(output / "recipe.json", recipe)
    prepared_files = {file.name: c.sha(file) for file in output.iterdir()
                      if file.is_file() and file.name not in ("cpu_receipt.json", "cpu_receipt.json.sha256")}
    receipt = dict(schema=c.RECEIPT_SCHEMA, status="FINALIZED", experiment=c.EXPERIMENT, policy=c.PRIMARY,
                   base_sha256=c.BASE_SHA, schedule_sha256=schedule_sha, normalization_sha256=stats["normalization_sha256"],
                   train_inventory_sha256=c.FROZEN_TRAIN_SHA, resume_qualified=False, sealed_test_opened=False,
                   source_files=qualification["source_files"], source_sha256=source_sha,
                   runtime_files={str(c.CACHE / "media_manifest.jsonl"): c.CACHE_MANIFEST_SHA, **qualification["hf_files"]},
                   prepared_files=prepared_files, hf_home=qualification["hf_home"], async_train=False,
                   effective_config_sha256=config_hash, recipe_sha256=c.digest(recipe),
                   released_base_stamp=qualification["base_stamp"], cpu_slurm_job_id=qualification["cpu_slurm_job_id"])
    c.require(c.file_stamp(c.BASE) == qualification["base_stamp"], "CPU-verified released checkpoint changed")
    receipt_path = output / "cpu_receipt.json"
    for name, checksum in receipt["runtime_files"].items():
        c.require(c.sha(name) == checksum, f"CPU runtime file changed before finalization: {name}")
    publish_metadata(receipt_path, receipt)
    if not receipt_path.with_name(receipt_path.name + ".sha256").exists():
        c.write_sidecar(receipt_path)
    c.validate_receipt(receipt_path)
    print(f"CPU_RECEIPT_FINALIZED={receipt_path}", flush=True)


def validate_saved_checkpoint(path, receipt_path, receipt):
    import torch

    from mibot.utils.joint_expanded_checkpoint import binding, validate_checkpoint

    path = path.resolve(strict=True)
    c.require(path.parent.name == "checkpoints" and path.parent.parent.parent == c.TRAIN_RUNS.resolve(),
              "Checkpoint must belong to this isolated joint experiment")
    if path.name.endswith("-graceful.ckpt"):
        c.verify_sidecar(path)
    directory = receipt_path.resolve(strict=True).parent
    report = c.read(directory / "policy_inventories.json")[c.PRIMARY]
    recipe = c.read(directory / "recipe.json")
    optimizer = c.read(directory / "optimizer_contract.json")
    expected = binding(recipe, report, receipt["effective_config_sha256"])
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    step = validate_checkpoint(saved, expected, report, optimizer_spec=optimizer)
    print(f"CHECKPOINT_FULL_STATE_VALIDATED={step} resume_qualified=false", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export_source = sub.add_parser("export-converter")
    export_source.add_argument("--repo", type=Path, default=WORKSTATION_REPO)
    export_source.add_argument("--output", type=Path, required=True)
    importer = sub.add_parser("import-workstation-converter")
    for name in ("archive", "handoff", "output"):
        importer.add_argument("--" + name, type=Path, required=True)
    verify_converter = sub.add_parser("verify-converter-policy")
    verify_converter.add_argument("--converter", type=Path, required=True)
    verify_converter.add_argument("--policy", type=Path, required=True)
    for name in ("converter", "policy"):
        verify_converter.add_argument("--" + name + "-sha256", required=True)
    template = sub.add_parser("policy-template")
    template.add_argument("--converter-sha256", required=True)
    template.add_argument("--output", type=Path, required=True)
    pack = sub.add_parser("pack-source")
    pack.add_argument("--output", type=Path, required=True)
    verify = sub.add_parser("verify-snapshot")
    verify.add_argument("--source-sha256", required=True)
    survey = sub.add_parser("survey")
    for name in ("train", "schedule", "output"):
        survey.add_argument("--" + name, type=Path, required=True)
    survey.add_argument("--state-config", type=Path, help="Write valid-only train normalization diagnostics")
    for name in ("converter", "policy"):
        survey.add_argument("--" + name, type=Path)
        survey.add_argument("--" + name + "-sha256")
    audit = sub.add_parser("audit")
    for name in ("output", "converter", "policy"):
        audit.add_argument("--" + name, type=Path, required=True)
    for name in ("source", "converter", "policy"):
        audit.add_argument("--" + name + "-sha256", required=True)
    schedule_review = sub.add_parser("schedule-review-template")
    schedule_review.add_argument("--preparation", type=Path, required=True)
    schedule_review.add_argument("--output", type=Path, required=True)
    publish = sub.add_parser("finalize")
    publish.add_argument("--output", type=Path, required=True)
    publish.add_argument("--source-sha256", required=True)
    publish.add_argument("--schedule-review", type=Path)
    publish.add_argument("--schedule-review-sha256")
    validate = sub.add_parser("validate-only")
    validate.add_argument("--receipt", type=Path, required=True)
    validate.add_argument("--checkpoint", type=Path, help="Validate full state offline without authorizing resume")
    args = parser.parse_args()
    if args.command == "export-converter":
        print(f"CONVERTER_SHA256={export(args.repo, args.output)}")
    elif args.command == "import-workstation-converter":
        print(f"CONVERTER_SHA256={import_workstation(args.archive, args.handoff, args.output)}")
    elif args.command == "verify-converter-policy":
        policy, proof = load_policy(args.converter, args.converter_sha256, args.policy, args.policy_sha256, MANIFEST_SHA)
        print(f"CONVERTER_POLICY_VERIFIED={proof.get('provenance', 'raw_git_object_proof')} timing={policy['timing']}")
    elif args.command == "policy-template":
        from mibot.utils.doosan_action_contract import require_sha
        print(write_json(args.output, policy_template(require_sha(args.converter_sha256), MANIFEST_SHA)))
    elif args.command == "pack-source":
        print(f"SOURCE_MANIFEST_SHA256={c.pack_snapshot(args.output)}")
    elif args.command == "verify-snapshot":
        print(f"SOURCE_FILES_VERIFIED={len(c.verify_source(c.SOURCE_ROOT, args.source_sha256))}")
    elif args.command == "survey":
        policy = proof = None
        evidence = (args.converter, args.converter_sha256, args.policy, args.policy_sha256)
        if any(evidence):
            if not all(evidence):
                parser.error("survey source review needs --converter, --converter-sha256, --policy and --policy-sha256")
            policy, proof = load_policy(*evidence, MANIFEST_SHA)
        state = read_state(args.state_config) if args.state_config else None
        args.output.mkdir(exist_ok=False)
        audit, plan, validity, _ = audit_train(args.train.resolve(strict=True), args.schedule.resolve(strict=True),
                                               args.output.resolve(strict=True), policy,
                                               converter_sha=args.converter_sha256, policy_sha=args.policy_sha256,
                                               converter_provenance=(proof.get("provenance", "raw_git_object_proof")
                                                                     if proof else None))
        if state is not None:
            stats = compute_statistics(args.train, plan, validity, state, args.output, converter_qualified=bool(policy))
            c.require(not stats["issues"], f"Review unresolved statistics in {args.output / 'statistics.json'}")
        status = "SOURCE_REVIEWED_TRAIN_ONLY" if policy else audit["status"]
        print(f"TRAIN_SURVEY={status} {args.output / 'audit.json'}", flush=True)
    elif args.command == "audit":
        qualify(args)
    elif args.command == "schedule-review-template":
        directory = args.preparation.resolve(strict=True)
        c.verify_sidecar(directory / "qualification.json")
        audit = c.read(directory / "audit.json")
        proposal = audit["proposal"]
        c.require(proposal is not None, "Exact schedule needs no review template")
        write_json(args.output, dict(schedule_review_context(directory, proposal), decision="pending", reason=""))
    elif args.command == "finalize":
        finalize(args.output, args.source_sha256, args.schedule_review, args.schedule_review_sha256)
    else:
        receipt = c.validate_receipt(args.receipt)
        print(f"CPU_RECEIPT_VALIDATED={receipt['source_sha256']}")
        if args.checkpoint:
            validate_saved_checkpoint(args.checkpoint, args.receipt, receipt)


if __name__ == "__main__":
    main()
