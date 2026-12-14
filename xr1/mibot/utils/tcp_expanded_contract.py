"""Portable identity and receipt checks for one offline TCP experiment."""
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

EXPERIMENT = "tcp_muon_expanded_trajectory_48k_v1"
PRIMARY = "last1_expanded_dit2_v1"
PARENT = "96b61e5a41298685c4f0bc249658f787aad4a8c4"
DECEMBER = "3803b1f5211c3257ad691d79c11f57f39f6cf15f"
BASE_SHA = "94d55a79122050a654b379664b644e874ff90d64ccd30a6a633f816555bcecf7"
SCHEDULE_SHA = "6f76453e8f92443532cdd4c3c082409aea1144c7900b1c66df54a5caa89e0a79"
INHERITED_SHA = "8f7bedb153ce13058a329bf7c2562ef21ee62234d83225354d6e5491bd42092d"
FROZEN_TRAIN_SHA = "1cb1cfc2491f4ae98942c26a7ece63bff5076fdd28322e98d9b83dcba287a548"
LANGUAGE_SHA = "21d8ffbdbfec2f9833339faaf0c5818c85cd5a135dcf474fe2d3f76cda1cf34d"
MUON48_SHA = "bb8d162332649304d6ef024a8bb604bed19abac82b2f8718c006c2cd06068125"
MUON48_EXPERIMENT_SHA = "1587c7d02680788130e08c76b6e0da2d29b1aa140f54ed2656fe5bf9a0be05d7"
NORM = {
    "mean": "45a9eca22f1aad531bf819d1a92b5b0f8e516ab40bb78730e78b59728bbd0485",
    "std": "db6bd8b7dff12de91ccbed93758127d83c1915b9243456461b1d0fcf2cc19aff",
    "q01": "bc6f2f66ffd59c0fc51a964fc1143f7eadad4e7944c9bda90000915a42fd1b9f",
    "q99": "df1cbd7bf0ce45254fc93f21976a80d6cc6e1013c0c7c59365155c65bcb298b8",
}
MOTION = {"first_5": 2.0, "next_5": 1.25, "remaining_20": 0.75}
MIXTURE = {"natural": 0.7, "translation": 0.1, "rotation": 0.1, "quiet": 0.1}
STEPS, BATCH, SEED, WORKERS = 48284, 24, 42, 4
STOP_AFTER_SECONDS = 23 * 3600 + 15 * 60
ASYNC_TRAIN = False
TRAINER_CONFIG = dict(precision="bf16-mixed", max_steps=STEPS, checkpoint_every_n_train_steps=2000,
                      accumulate_grad_batches=1, gradient_clip_val=1.0, gradient_clip_algorithm="norm",
                      stop_after_seconds=STOP_AFTER_SECONDS)
HPC = Path("/hpcwork/zk443626/robotics_thesis")
HOME = Path("/home/zk443626/robotics_thesis")
HIST = HPC / "runs/xr1_motion_muon_l1_20261119_161501"
HIST_SOURCE = HOME / "worktrees/xr1_motion_muon_l1_48k_v1"
INHERITED = HPC / "runs/xr1-fresh-9b04eb66889347cdb121b9be52b8f7d6/project_xr1_doosan/xr1_doosan_b24_experimental_v1/resolved_compact_config.json"
TRAIN = HPC / "transfer/xr1_claix_transfer_v1/dataset_v2/splits/train"
BASE = HPC / "transfer/xr1_claix_transfer_v1/pretrained/Xiaomi-Robotics-1-5B/model_states.pt"
CACHE = HPC / "cache/frames_zip/v1"
SCHEDULE = HIST / "schedules/natural"
PREPARATIONS = HPC / "preparations" / EXPERIMENT
TRAIN_RUNS = HPC / "runs" / EXPERIMENT
SOURCE_ROOT = Path(__file__).resolve().parents[3]
KIT = SOURCE_ROOT / "xr1/experiments" / EXPERIMENT
RECEIPT_SCHEMA = "xr1-tcp-expanded-cpu-receipt-v1"
CHECKPOINT_SCHEMA = "xr1-tcp-expanded-lightning-v1"
RUNNER_TYPE = "DoosanTCPExpandedRunner"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def exclusive_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    # Publish without permitting a concurrent writer to replace a receipt.
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def verify_sidecar(path, sidecar=None):
    path = Path(path).resolve(strict=True)
    sidecar = sidecar or path.with_name(path.name + ".sha256")
    require(Path(sidecar).read_text().split() == [sha(path), path.name], f"Checksum mismatch: {path}")
    return path


def write_sidecar(path, checksum=None):
    path = Path(path)
    with path.with_name(path.name + ".sha256").open("x") as stream:
        stream.write(f"{checksum or sha(path)}  {path.name}\n")


def file_stamp(path):
    stat = Path(path).stat()
    return dict(inode=stat.st_ino, size=stat.st_size, mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns)


def manifest(path):
    result = {}
    for line in Path(path).read_text().splitlines():
        checksum, name = line.split()
        name = name.removeprefix("*")
        file = Path(name)
        require(re.fullmatch(r"[a-f0-9]{64}", checksum) and not file.is_absolute()
                and ".." not in file.parts and name not in result, f"Unsafe checksum entry: {name}")
        result[name] = checksum
    return result


def verify_files(root, files):
    root = Path(root).resolve(strict=True)
    for name, checksum in files.items():
        path = (root / name).resolve(strict=True)
        require(path.is_relative_to(root) and sha(path) == checksum, f"Artifact mismatch: {path}")


def normalizations(data):
    for name, expected in NORM.items():
        array = np.ascontiguousarray(data[name], dtype="<f4")
        shape = (30, 60) if name in ("mean", "std") else (1, 60)
        require(array.shape == shape and np.isfinite(array).all()
                and hashlib.sha256(array.tobytes()).hexdigest() == expected, f"Normalization drift: {name}")
    return NORM.copy()


def processor_file_paths(hf_home):
    from transformers.utils.hub import cached_file

    required = ("config.json", "preprocessor_config.json", "tokenizer_config.json")
    optional = ("processor_config.json", "video_preprocessor_config.json", "tokenizer.json",
                "chat_template.json", "chat_template.jinja", "merges.txt", "vocab.json",
                "special_tokens_map.json", "added_tokens.json")
    files = {}
    for name in required + optional:
        found = cached_file("Qwen/Qwen3-VL-4B-Instruct", name, local_files_only=True,
                            _raise_exceptions_for_missing_entries=False)
        if found is not None:
            path = Path(found)
            require(path.resolve().is_relative_to(hf_home), f"Processor/config escaped audited HF_HOME: {path}")
            files[name] = path
    require(all(name in files for name in required)
            and ("tokenizer.json" in files or {"merges.txt", "vocab.json"} <= files.keys()),
            "Offline Qwen processor/config snapshot is incomplete")
    return files


def validate_model_data(config, *, historical=False):
    params = config["model"]["params"]
    model = params["model"]
    data = config["data"]["params"]["train_datasets"]
    normalizations(data)
    require(model["type"] == "xr1" and isinstance(model["async_train"], bool)
            and model["freq_coefficient"] == 1.0 and model["freq_excluded_dims"] == [17, 18, 19]
            and model["attn_implementation"] == "sdpa"
            and model["ffn_gradient_checkpointing"] is False
            and model["vision_gradient_checkpointing"] is False, "Inherited model settings differ")
    if not historical:
        require(config["model"]["type"] == RUNNER_TYPE and model["async_train"] is ASYNC_TRAIN
                and config["trainer"] == TRAINER_CONFIG and "motion_experiment" not in params,
                "Effective TCP runner, trainer, or async setting differs")
    require(data["paths"] == [str(TRAIN)] and data["use_wrench"] is False
            and data["semantic_action_key"] == "actions.semantic" and data["action_length"] == 30
            and data["batch_size"] == BATCH and "motion_focus_plan_dir" in data
            and Path(data["motion_focus_plan_dir"]).resolve() == SCHEDULE.resolve()
            and data["deterministic_replay"] is True and data["sampler_seed"] == SEED
            and data["num_workers"] == WORKERS and data["persistent_workers"] is True
            and data["in_order"] is True and data["prefetch_factor"] == 2
            and data["worker_timeout"] == 600 and data["zip_integrity_policy"] == "immutable",
            "Inherited loader settings differ")
    require(Path(params["pretrained"]).resolve() == BASE.resolve()
            and params["compact_fp32"]["pretrained_sha256"] == BASE_SHA
            and params["compact_fp32"]["language_sha256"] == LANGUAGE_SHA
            and params["compact_fp32"]["last_n"] == 1
            and model.get("motion_focus_loss") == MOTION, "Historical base or motion profile differs")
    for key, value in dict(data_horizon=STEPS, world_size=1, batch_size=BATCH, sampler_seed=SEED,
                           num_workers=WORKERS, resume_step=0).items():
        require(params["compact_fp32"].get(key) == value, f"Historical replay differs: {key}")
    require(data.get("resume_step") == 0 and config["data"]["params"]["max_steps"] == STEPS,
            "Historical data horizon or initial cursor differs")
    return params, data


def package_files():
    files = {
        path.relative_to(SOURCE_ROOT).as_posix(): sha(path)
        for directory in ("xr1/mibot", "xr1/tests", "xr1/tools", f"xr1/experiments/{EXPERIMENT}")
        for path in sorted((SOURCE_ROOT / directory).rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
        and (path.suffix in (".py", ".sh", ".sbatch", ".json", ".sha256", ".yaml", ".md", ".txt", ".csv")
             or path.name == "SHA256SUMS")
        and path.name not in ("REVIEW.md", "PACKAGE.sha256")
    }
    mask = "xr1/experiments/motion_focus_v1/motion_focus_manifest.json"
    files[mask] = sha(SOURCE_ROOT / mask)
    return files


def validate_receipt(path):
    path = verify_sidecar(path)
    require(path.parent.parent == PREPARATIONS.resolve() and path.name == "cpu_receipt.json",
            "Receipt must come from the isolated CLAIX preparation root")
    receipt = read(path)
    require(receipt["schema"] == RECEIPT_SCHEMA and receipt["status"] == "FINALIZED"
            and receipt["experiment"] == EXPERIMENT and receipt["policy"] == PRIMARY
            and receipt["baseline_job"] == 5888912 and receipt["parent"] == PARENT
            and receipt["base_sha256"] == BASE_SHA and receipt["schedule_sha256"] == SCHEDULE_SHA
            and receipt["normalization_sha256"] == NORM and receipt["train_inventory_sha256"] == FROZEN_TRAIN_SHA
            and receipt["async_train"] is ASYNC_TRAIN
            and receipt["resume_qualified"] is False and receipt["sealed_test_opened"] is False,
            "Missing finalized provenance or wrong experiment receipt")
    verify_files(path.parent, receipt["prepared_files"])
    require(receipt["source_files"] == package_files()
            and receipt["source_sha256"] == digest(receipt["source_files"]), "Qualified source changed")
    recipe = read(path.parent / "recipe.json")
    cfg = read(path.parent / "effective_config.json")
    validate_model_data(cfg)
    require(receipt["effective_config_sha256"] == recipe["effective_config_sha256"]
            == receipt["prepared_files"]["effective_config.json"]
            and receipt["recipe_sha256"] == digest(recipe) and recipe["async_train"] is ASYNC_TRAIN
            and recipe["source_sha256"] == receipt["source_sha256"], "Effective TCP recipe binding differs")
    require(receipt["runtime_files"][str(BASE)] == BASE_SHA
            and receipt["runtime_files"][str(SCHEDULE / "sample_global_indices.npy")] == SCHEDULE_SHA,
            "Receipt lacks pinned base or original schedule")
    require(file_stamp(BASE) == receipt["released_base_stamp"], "CPU-verified released base changed")
    for path_str, checksum in receipt["runtime_files"].items():
        bound = Path(path_str)
        if bound != BASE:
            require(sha(bound) == checksum, f"Runtime input drift: {bound}")
    return receipt
