"""Portable identity, standalone source snapshot and finalized joint receipt."""
import shutil
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from mibot.utils import tcp_expanded_contract as upstream
from mibot.utils.doosan_action_contract import ACTION_EPS, DECODER, JOINT_ORDER, STATE_HASHES, array_sha, require_sha
from mibot.utils.doosan_joint_action import validate_action_stats
from mibot.utils.joint_converter import DOCUMENTED_TIMING, GRIPPER_HORIZON, POLICY
from mibot.utils.joint_expanded_schedule import MANIFEST_SHA, load_original, load_validity, valid_draws
from mibot.utils.tcp_expanded_contract import (
    BASE, BASE_SHA, BATCH, CACHE, FROZEN_TRAIN_SHA, HIST, HOME, HPC, INHERITED, INHERITED_SHA, LANGUAGE_SHA,
    MOTION, PRIMARY, SCHEDULE, SCHEDULE_SHA, SEED, SOURCE_ROOT, STEPS, TRAIN,
    WORKERS, digest, exclusive_json, file_stamp, manifest, processor_file_paths, read, require, sha,
    verify_files, verify_sidecar, write_sidecar,
)

EXPERIMENT = "joint_observation_relative_muon_expanded_v2"
REPRESENTATION = "joint_observation_relative_v2"
RUNNER_TYPE = "DoosanJointExpandedRunner"
DATA_TYPE = "DoosanJointExpandedDataModule"
MODEL_TYPE = "xr1_joint_expanded"
ROLLBACK = "6124c4908fdd6375d518b520cb3c0aa81aba0b3a"
PARENT = "3803b1f5211c3257ad691d79c11f57f39f6cf15f"
MUON48_PARENT = "96b61e5a41298685c4f0bc249658f787aad4a8c4"
ASYNC_TRAIN = False
# Joint-only walltime: do not change the shared TCP contract.
ALLOCATION_SECONDS = 23 * 3600 + 55 * 60
CHECKPOINT_RESERVE_SECONDS = 20 * 60
STOP_AFTER_SECONDS = ALLOCATION_SECONDS - CHECKPOINT_RESERVE_SECONDS
TRAINER_CONFIG = dict(upstream.TRAINER_CONFIG, stop_after_seconds=STOP_AFTER_SECONDS)
KIT = SOURCE_ROOT / "xr1/experiments" / EXPERIMENT
STAGED = HOME / "worktrees" / ("xr1_" + EXPERIMENT)
PREPARATIONS = HPC / "preparations" / EXPERIMENT
TRAIN_RUNS = HPC / "runs" / EXPERIMENT
RECEIPT_SCHEMA = "xr1-joint-expanded-cpu-receipt-v2"
CHECKPOINT_SCHEMA = "xr1-joint-expanded-lightning-v2"
SCHEDULE_REVIEW_SCHEMA = "xr1-joint-expanded-schedule-review-v2"
AUDIT_SCHEMA = "xr1-joint-expanded-untrimmed-train-audit-v2"
CACHE_MANIFEST_SHA = "aabf3cae952aaf36fca827bf9d85c3df8430bbfc2aa8348b2feada797ddcff25"
RELEASED_INVENTORY_SHA = "852c4f07bc2e14fb43b2cee06b06f3a97e24c5c6c6322fa6649b60aa702db5fd"
MUON48_PROVENANCE_SHA = "f2803737577a3676592bcec6269d67685e791055e547be974b9000b70e726980"
OFFLINE_ENV = HOME / "configs/xr1_hf_offline.env"
HISTORICAL_MASK = SOURCE_ROOT / "xr1/experiments/motion_focus_v1/motion_focus_manifest.json"
HISTORICAL_BUILDER = SOURCE_ROOT / "xr1/experiments/longrun_motion_lr_v1/build_motiononly_schedule.py"
SELECTION_SHA = "90d90e94c370990a874dd51becf6cd1c9c8e9fb31efa608b4f1612bb6595ac96"
ENDPOINT = dict(horizons=[3, 5, 8], maximum=0.1, ramp_steps=[500, 2000], smooth_l1_beta=1.0,
                denominator="row_std_plus_action_epsilon_with_positive_floor", floor_rad=1e-6,
                reduction="equal_nonempty_horizon_joint_cells")


def original_schedule(directory=SCHEDULE):
    return load_original(directory, KIT / "historical/train_episode_inventory.json", HISTORICAL_MASK)


def source_paths(root=SOURCE_ROOT):
    paths = [root / path.relative_to(SOURCE_ROOT) for path in (HISTORICAL_MASK, HISTORICAL_BUILDER)]
    # The legacy fixture suite reads its production YAML and v1 Slurm wrappers.
    for directory in ("xr1/mibot", "xr1/tools", "xr1/tests", "xr1/configs",
                      "xr1/experiments/joint_observation_relative_v1", f"xr1/experiments/{EXPERIMENT}"):
        paths.extend(p for p in (root / directory).rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts
                     and p.suffix in (".py", ".md", ".json", ".sh", ".sbatch", ".yaml", ".yml"))
    for path in paths:
        require(path.resolve(strict=True) == path, f"Source snapshot requires regular in-tree paths: {path}")
    return sorted(path.relative_to(root).as_posix() for path in paths)


def pack_snapshot(output):
    output = Path(output).resolve()
    require(not output.is_relative_to(SOURCE_ROOT), "Snapshot output must be outside the source checkout")
    output.mkdir(exist_ok=False)
    files = source_paths()
    for name in files:
        dest = output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SOURCE_ROOT / name, dest)
    with (output / "SOURCE.sha256").open("x") as stream:
        for name in files:
            stream.write(f"{sha(output / name)}  {name}\n")
    return sha(output / "SOURCE.sha256")


def verify_source(root, approved_sha):
    root = Path(root).resolve(strict=True)
    spec = root / "SOURCE.sha256"
    require(sha(spec) == require_sha(approved_sha), "Snapshot differs from the reviewed source manifest")
    files = manifest(spec)
    require(set(files) == set(source_paths(root)), "Source file inventory differs from the standalone snapshot")
    verify_files(root, files)
    return files


def action_contract(*, source_sha, audit_sha, stats_sha, schedule_sha, policy_sha, converter_sha,
                    normalization, review_sha):
    value = dict(schema="xr1-joint-action-contract-v2", experiment=EXPERIMENT, representation=REPRESENTATION,
                 decoder=DECODER, joint_order=list(JOINT_ORDER), motion_units="rad", joint_velocity_units="rad/s",
                 row_k="q_observed_t_plus_k_minus_q_observed_t_for_k_1_to_30", raw_reference="proprios.joint_pos",
                 gripper="original_binary_next_source_target", gripper_horizon=GRIPPER_HORIZON,
                 gripper_channel=6, shape=[30, 60], state="original_force_free_19_of_60", state_shape=[1, 60],
                 policy=PRIMARY, validity_policy=POLICY, data_view="historical_muon48_untrimmed_train",
                 base_sha256=BASE_SHA, source_manifest_sha256=source_sha, audit_sha256=audit_sha,
                 train_inventory_sha256=FROZEN_TRAIN_SHA, statistics_sha256=stats_sha, schedule_sha256=schedule_sha,
                 original_schedule_sha256=SCHEDULE_SHA, original_schedule_manifest_sha256=MANIFEST_SHA,
                 schedule_review_sha256=review_sha, validity_review_sha256=policy_sha, converter_sha256=converter_sha,
                 normalization_sha256=normalization, action_epsilon=ACTION_EPS)
    for k in ("source_manifest_sha256", "audit_sha256", "statistics_sha256", "schedule_sha256",
              "validity_review_sha256", "converter_sha256"):
        require_sha(value[k])
    if schedule_sha == SCHEDULE_SHA:
        require(review_sha is None, "Original schedule has no replacement review")
    else:
        require_sha(review_sha)
    require(set(normalization) == {"mean", "std", "q01", "q99"}
            and all(normalization[k] == v for k, v in STATE_HASHES.items()), "State normalization changed")
    for checksum in normalization.values():
        require_sha(checksum)
    return value


def validate_action(value):
    require(isinstance(value, Mapping) and value.get("representation") == REPRESENTATION
            and value.get("schema") == "xr1-joint-action-contract-v2", "Expected the versioned joint action contract")
    expected = action_contract(
        source_sha=value["source_manifest_sha256"], audit_sha=value["audit_sha256"], stats_sha=value["statistics_sha256"],
        schedule_sha=value["schedule_sha256"], policy_sha=value["validity_review_sha256"],
        converter_sha=value["converter_sha256"], normalization=value["normalization_sha256"],
        review_sha=value["schedule_review_sha256"],
    )
    require(value == expected, "Joint action contract differs in representation, interpretation or provenance")
    return expected


def validate_normalizations(data, expected):
    for name, checksum in expected.items():
        array = np.asarray(data[name], dtype="<f4")
        shape = (30, 60) if name in ("mean", "std") else (1, 60)
        require(array.shape == shape and np.isfinite(array).all() and array_sha(array) == checksum,
                f"Joint normalization drift: {name}")
    validate_action_stats(data["mean"], data["std"])
    return expected


def validate_loader(data):
    action = validate_action(data["joint_action_contract"])
    expected = dict(action_representation=REPRESENTATION, paths=[str(TRAIN)], use_wrench=False,
                    semantic_action_key="actions.semantic", action_length=30, batch_size=BATCH,
                    deterministic_replay=True, sampler_seed=SEED, num_workers=WORKERS, persistent_workers=True,
                    in_order=True, prefetch_factor=2, pin_memory=False, worker_timeout=600, zip_integrity_policy="immutable",
                    resume_step=0)
    require(all(data.get(key) == value for key, value in expected.items()) and "motion_focus_plan_dir" not in data,
            "Joint loader differs from the approved train-only view")
    require(Path(data["joint_audit_dir"]).is_absolute() and Path(data["joint_schedule_path"]).is_absolute(),
            "Joint artifacts must use absolute paths")
    validate_normalizations(data, action["normalization_sha256"])


def validate_model_data(cfg):
    params = cfg["model"]["params"]
    model = params["model"]
    datamodule = cfg["data"]["params"]
    data = datamodule["train_datasets"]
    require(cfg["model"]["type"] == RUNNER_TYPE and cfg["data"]["type"] == DATA_TYPE
            and cfg["trainer"] == TRAINER_CONFIG and model["type"] == MODEL_TYPE
            and model["async_train"] is False and model["motion_focus_loss"] == MOTION
            and model["freq_coefficient"] == 1.0 and model["freq_excluded_dims"] == [6, 17, 18, 19]
            and model["attn_implementation"] == "sdpa" and model["ffn_gradient_checkpointing"] is False
            and model["vision_gradient_checkpointing"] is False and params["pretrained"] == str(BASE)
            and datamodule["max_steps"] == STEPS, "Joint effective recipe or base configuration changed")
    replay = dict(data_horizon=STEPS, world_size=1, batch_size=BATCH, sampler_seed=SEED, num_workers=WORKERS,
                  resume_step=0, accumulate_grad_batches=1, last_n=1, rollback_commit=ROLLBACK,
                  pretrained_sha256=BASE_SHA, language_sha256=LANGUAGE_SHA)
    require(params["compact_fp32"] == replay and "motion_experiment" not in params
            and data["joint_action_contract"] == validate_action(model["action_contract"]), "Joint replay/identity changed")
    validate_loader(data)
    return params, data


def validate_schedule_review(path, checksum, expected):
    require(path is not None and checksum is not None and sha(path) == require_sha(checksum),
            "Replacement schedule needs the separately approved review SHA")
    approval = read(path)
    require(all(approval.get(key) == value for key, value in expected.items())
            and approval.get("decision") == "approved"
            and isinstance(approval.get("reason"), str) and approval["reason"].strip(),
            "Approval does not match the reviewed audit and proposed draw array")
    return approval["candidate_sha256"]


def runtime_dataset(data):
    validate_loader(data)
    action = data["joint_action_contract"]
    directory = Path(data["joint_audit_dir"]).resolve(strict=True)
    require(sha(directory / "audit.json") == action["audit_sha256"]
            and sha(directory / "statistics.json") == action["statistics_sha256"], "Joint audit/statistics changed")
    audit = read(directory / "audit.json")
    require(audit["schema"] == AUDIT_SCHEMA and audit["status"] == "AUDITED"
            and audit["qualification_scope"] == "CLAIX_CPU_AUDIT" and audit["timing"] == DOCUMENTED_TIMING
            and audit["train_root"] == str(TRAIN) and audit["source_sha256"] == action["source_manifest_sha256"]
            and audit["converter_sha256"] == action["converter_sha256"]
            and audit["policy_sha256"] == action["validity_review_sha256"], "Joint validity provenance changed")
    plan = original_schedule()
    validity = load_validity(directory / "validity.npz", audit["validity_sha256"], plan.rows)
    path = Path(data["joint_schedule_path"]).resolve(strict=True)
    if action["schedule_review_sha256"] is None:
        require(path == (SCHEDULE / "sample_global_indices.npy").resolve() and not audit["coverage"]["unusable_draws"],
                "Exact schedule requires zero invalid anchors")
    else:
        require(path == directory / "candidate_indices.npy"
                and sha(path) == action["schedule_sha256"] == audit["proposal"]["candidate_sha256"]
                and sha(directory / "schedule_approval.json") == action["schedule_review_sha256"],
                "Reviewed joint schedule changed")
        candidate = np.load(path, allow_pickle=False)
        require(candidate.dtype == plan.indices.dtype and candidate.shape == plan.indices.shape
                and 0 <= candidate.min() <= candidate.max() < plan.rows, "Invalid approved schedule shape or bounds")
        plan.indices = candidate
    require(valid_draws(validity, plan.indices).all(), "Scheduled joint anchor lost required first-row supervision")
    return plan, validity


def verify_prepared(directory, *, workstation=False):
    directory = Path(directory).resolve(strict=True)
    path = verify_sidecar(directory / "cpu_receipt.json")
    receipt = read(path)
    require(receipt["schema"] == RECEIPT_SCHEMA and receipt["status"] == "FINALIZED"
            and receipt["experiment"] == EXPERIMENT and receipt["policy"] == PRIMARY
            and receipt["base_sha256"] == BASE_SHA and receipt["train_inventory_sha256"] == FROZEN_TRAIN_SHA
            and receipt["resume_qualified"] is False and receipt["sealed_test_opened"] is False
            and receipt["async_train"] is False, "Missing finalized joint receipt or wrong semantics")
    files = verify_source(SOURCE_ROOT, receipt["source_sha256"])
    require(receipt["source_files"] == files, "CPU source snapshot inventory differs")
    core = {"recipe.json", "effective_config.json", "optimizer_contract.json", "policy_inventories.json", "qualification.json"}
    paths = receipt["prepared_files"]
    require(core <= paths.keys(), "Finalized receipt omitted required artifacts")
    verify_files(directory, {name: paths[name] for name in core} if workstation else paths)
    cfg = read(directory / "effective_config.json")
    _, data = validate_model_data(cfg)
    action = data["joint_action_contract"]
    recipe = read(directory / "recipe.json")
    qualification = read(directory / "qualification.json")
    require(qualification["source_sha256"] == receipt["source_sha256"]
            and qualification["audit_sha256"] == action["audit_sha256"]
            and qualification["statistics_sha256"] == action["statistics_sha256"]
            and qualification["converter"]["commit"] == qualification["policy"]["converter_commit"]
            and qualification["policy"]["converter_sha256"] == action["converter_sha256"]
            and qualification["policy_file_sha256"] == action["validity_review_sha256"],
            "Joint receipt does not bind CPU converter and statistics qualification")
    require(receipt["effective_config_sha256"] == recipe["effective_config_sha256"] == paths["effective_config.json"]
            and receipt["recipe_sha256"] == digest(recipe) and recipe["async_train"] is False
            and recipe["endpoint"] == ENDPOINT and recipe["action_contract"] == action
            and action["source_manifest_sha256"] == receipt["source_sha256"] == recipe["source_sha256"]
            and action["schedule_sha256"] == receipt["schedule_sha256"]
            and action["normalization_sha256"] == receipt["normalization_sha256"],
            "Joint receipt/config/schedule/decoder bindings differ")
    return receipt


def validate_receipt(path):
    require(SOURCE_ROOT == STAGED.resolve(), "Use the qualified CLAIX source snapshot")
    path = Path(path).resolve(strict=True)
    require(path.parent.parent == PREPARATIONS.resolve() and path.name == "cpu_receipt.json",
            "Use the isolated joint preparation receipt")
    receipt = verify_prepared(path.parent)
    require(file_stamp(BASE) == receipt["released_base_stamp"], "CPU-verified released base changed")
    require(receipt["runtime_files"].get(str(CACHE / "media_manifest.jsonl")) == CACHE_MANIFEST_SHA,
            "Receipt lacks the audited original ZIP cache")
    for name, checksum in receipt["runtime_files"].items():
        require(sha(Path(name)) == checksum, f"Joint runtime file drift: {name}")
    return receipt
