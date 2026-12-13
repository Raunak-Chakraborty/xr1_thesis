#!/usr/bin/env python3
"""Fresh-only Job6271818 joint candidate, with a CPU preflight before H100 use."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mibot.utils.doosan_action_contract import (
    BASE_COMMIT, EFFECTIVE, JOINT, LANGUAGE, RECIPE, RELEASED_BASE,
    canonical_json, checked_file, file_sha, sha256, write_json,
)
from mibot.utils.doosan_joint_artifacts import (
    EXPERIMENT, LOADER, PREFLIGHT, REPO, approved_source, read_receipt, verified_training_artifacts, verify_scale_review,
)
from mibot.utils.doosan_joint_validity import verify_train_bytes

STEPS = 48284
BATCH = 24
SAVE_EVERY = 2000
CONFIG = "effective_model_data_config.json"
FRAMEWORK_SCHEMA = "xr1_joint_framework_gate_v1"


def derive_config(directory, artifact):
    audit, _, _, _, arrays, contract = artifact
    evidence = Path(audit["reference_evidence"])
    original = json.loads(checked_file(evidence / CONFIG, EFFECTIVE).read_bytes())
    original["baseline_effective_config_sha256"] = EFFECTIVE
    original["representation"] = JOINT
    model, data = original["model"], original["data"]
    model["type"] = "DoosanJointFreshRunner"
    p = model["params"]
    p["model"].update(type="xr1_joint_relative", action_contract=contract)
    p["compact_fp32"]["source_commit"] = json.loads((Path(directory) / "source.json").read_bytes())["commit"]
    p["motion_experiment"]["trial_id"] = JOINT
    data["type"] = "DoosanJointDataModule"
    data["params"]["train_datasets"].update(
        paths=[audit["train_root"]], motion_focus_plan_dir=str(evidence / "schedules/natural"),
        action_representation=JOINT, joint_audit_dir=str(Path(directory).resolve(strict=True)),
        joint_action_contract=contract, **{key: a.tolist() for key, a in arrays.items()},
    )
    return original


def framework_versions():
    return {package: importlib.metadata.version(package)
            for package in ("torch", "torchvision", "transformers", "lightning", "mmengine",
                            "pytorch-optimizer", "liger-kernel", "Pillow", "numpy")}


def optimizer_qualification():
    """Probe the real pinned backend on CPU and document effective fallback and state."""
    import torch

    from mibot.utils.doosan_fresh_optimizer import create_motion_optimizer

    parameters = [
        ("model.dit.layers.35.matrix", torch.nn.Parameter(torch.ones(4, 4))),
        ("model.other.weight", torch.nn.Parameter(torch.ones(4, 4))),
        ("model.other.bias", torch.nn.Parameter(torch.ones(4))),
    ]
    optimizer, _ = create_motion_optimizer(parameters, last_n=1, kind="hybrid_muon",
                                           adamw_lr=2e-5, muon_lr=7.5e-5)
    before = [p.detach().clone() for _, p in parameters]
    for _ in range(2):
        initial = [p.detach().clone() for _, p in parameters]
        for _, p in parameters:
            p.grad = torch.full_like(p, 0.125)
        optimizer.step()
        if any(torch.equal(start, p.detach()) or not p.isfinite().all() for start, (_, p) in zip(initial, parameters)):
            raise ValueError("Pinned CPU Muon or fallback failed to update")
    if any(torch.equal(start, p.detach()) for start, (_, p) in zip(before, parameters)):
        raise ValueError("Pinned CPU Muon or fallback did not make real updates")
    saved = optimizer.state_dict()
    spec = {"group_order": [], "groups": {}, "defaults": {}}
    for key, value in optimizer.defaults.items():
        spec["defaults"][key] = json.loads(json.dumps(value))
    for group in saved["param_groups"]:
        name = group["group_name"]
        if group["use_muon"] != (name == "muon_hidden_matrix"):
            raise ValueError("Pinned backend changed optimizer group routing")
        identifier, = group["params"]
        state = {}
        for key, value in saved["state"][identifier].items():
            if isinstance(value, torch.Tensor):
                if not value.isfinite().all():
                    raise ValueError("Nonfinite CPU optimizer state")
                shape = "scalar" if value.ndim == 0 else "parameter"
                if shape == "parameter" and value.shape != optimizer.param_groups[len(spec["group_order"])]["params"][0].shape:
                    raise ValueError("Unexpected CPU optimizer state shape")
                state[key] = {"kind": "tensor", "dtype": str(value.dtype), "shape": shape,
                              "step": key == "step" and value.numel() == 1 and value.item() == 2}
            elif type(value) in (int, float, bool):
                state[key] = {"kind": type(value).__name__, "step": key == "step" and value == 2}
            else:
                raise ValueError(f"Unqualified optimizer state field {key}")
        if (group.get("step") is not None and group["step"] != 2
                or ("step" in state and not state["step"]["step"]) or not state):
            raise ValueError("Unexpected CPU optimizer state or step counter")
        spec["group_order"].append(name)
        spec["groups"][name] = {
            "settings": {key: json.loads(json.dumps(value)) for key, value in group.items()
                         if key not in ("params", "lr", "step")},
            "group_step": group.get("step") == 2, "state": state, "initial_lr": group["lr"],
        }
    if spec["group_order"] != ["muon_hidden_matrix", "adamw_decay", "adamw_no_decay"]:
        raise ValueError("CPU optimizer did not exercise Muon and both fallback groups")
    if [spec["groups"][n]["initial_lr"] for n in spec["group_order"]] != [7.5e-5, 2e-5, 2e-5]:
        raise ValueError("Optimizer default learning rate changed")
    return spec


def assert_isolated(run_root, audit, directory):
    root = Path(run_root).resolve()
    for path in (directory, audit["train_root"], audit["reference_evidence"],
                 os.environ["XR1_DOOSAN_ZIP_CACHE_ROOT"], REPO):
        protected = Path(path).resolve(strict=True)
        if root.is_relative_to(protected) or protected.is_relative_to(root):
            raise ValueError(f"Run root overlaps protected input: {protected}")
    if root.exists() or not root.parent.is_dir():
        raise ValueError("Run root must be fresh with an existing parent")
    return root


def prepare(directory, run_root):
    from tools.xr1_joint_loader_gate import cached_manifest

    if any(os.getenv(k) != value for k, value in {
        "MAX_LENGTH": "12288", "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "WANDB_MODE": "disabled",
    }.items()):
        raise ValueError("Missing offline and deterministic runtime settings")
    if os.getenv("XR1_LOADER_DIAGNOSTICS_JSON"):
        raise ValueError("Unreviewed loader diagnostic overrides are disallowed")
    directory = Path(directory).resolve(strict=True)
    artifact = verified_training_artifacts(directory)
    audit, _, plan, stats, _, contract = artifact
    source = approved_source(os.environ["XR1_APPROVED_SOURCE_MANIFEST_SHA256"])
    if contract["source_manifest_sha256"] != os.environ["XR1_APPROVED_SOURCE_MANIFEST_SHA256"]:
        raise ValueError("CPU audit source differs from approved source")
    root = assert_isolated(run_root, audit, directory)
    verify_train_bytes(audit["train_root"], plan)
    framework_path = Path(os.environ["XR1_FRAMEWORK_RECEIPT"]).resolve(strict=True)
    framework = read_receipt(framework_path, FRAMEWORK_SCHEMA)
    if (framework["status"] != "PASS" or framework["source_manifest_sha256"] != contract["source_manifest_sha256"]
            or framework["versions"] != framework_versions()):
        raise ValueError("Framework gate not qualified for current source and packages")
    loader_path = directory / LOADER
    loader = read_receipt(loader_path, "xr1_joint_loader_gate_v1")
    if (loader["status"] != "PASS" or loader["action_contract"] != contract or loader["workers"] != [0, 4]
            or loader["audit_sha256"] != contract["audit_sha256"] or loader["batches_per_case"] != 2
            or loader["cache_manifest_sha256"] != file_sha(cached_manifest())):
        raise ValueError("Real loader/cache gate not qualified")
    config = derive_config(directory, artifact)
    pretrained = Path(config["model"]["params"]["pretrained"])
    if root.is_relative_to(pretrained.parent.resolve(strict=True)) or pretrained.resolve().is_relative_to(root):
        raise ValueError("Run root overlaps released checkpoint")
    checked_file(pretrained, RELEASED_BASE)
    checked_file(REPO / "xr1/configs/language/doosan_assembly_language_v2.yaml", LANGUAGE)
    optimizer = optimizer_qualification()
    if optimizer != framework["optimizer"]:
        raise ValueError("Pinned Muon/fallback CPU qualification changed")
    receipt = {
        "schema": "xr1_joint_cpu_preflight_v1", "status": "PASS", "run_root": str(root),
        "source_commit": source["commit"], "action_contract": contract,
        "framework_sha256": file_sha(framework_path), "loader_sha256": file_sha(loader_path),
        "effective_config_sha256": sha256(canonical_json(config)), "optimizer": optimizer,
        "experiment_sha256": file_sha(EXPERIMENT / "experiment_contract.json"),
        "baseline_effective_config_sha256": EFFECTIVE, "baseline_recipe_sha256": RECIPE,
        "released_base_sha256": RELEASED_BASE, "language_sha256": LANGUAGE, "resume_bitwise_qualified": False,
        "near_zero_scale_review_sha256": None if stats["scale_status"] == "PASS" else verify_scale_review(directory, stats),
    }
    return root, directory, config, receipt


def train(root, directory, config, receipt):
    import torch
    from lightning import Trainer, seed_everything
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    from lightning.pytorch.strategies import DDPStrategy
    from mmengine import Config, DATASETS

    import mibot.data.datamodule.doosan_joint_datamodule
    import mibot.models.VLA.XR1_joint
    import mibot.models.runner.doosan_joint_runner
    from mibot.data.datamodule.doosan_datamodule import shutdown_loader
    from mibot.models import MIMODEL
    from tools.xr1_joint_health import checkpoint_receipt, joint_health

    if (not os.getenv("SLURM_JOB_ID") or os.getenv("WORLD_SIZE") != "1" or os.getenv("RANK") != "0"
            or torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name(0)):
        raise ValueError("Training requires one H100 inside the approved Slurm/DDP allocation")
    root.mkdir(exist_ok=False)
    write_json(root / CONFIG, config)
    write_json(root / "cpu_preflight.json", receipt)
    identity = {k: receipt[k] for k in ("source_commit", "action_contract", "effective_config_sha256",
                                        "experiment_sha256", "released_base_sha256", "language_sha256")}
    identity.update(baseline_commit=BASE_COMMIT, optimizer_qualification_sha256=sha256(canonical_json(receipt["optimizer"])))
    write_json(root / "launch.json", {"identity_before_model_routing": identity,
               "slurm_job_id": os.environ["SLURM_JOB_ID"], "approved_cpu_preflight_sha256": file_sha(directory / PREFLIGHT)})
    seed_everything(42, workers=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=False)

    class JointCheckpoint(ModelCheckpoint):
        def _save_checkpoint(self, trainer, filepath):
            if Path(filepath).exists():
                raise FileExistsError(filepath)
            super()._save_checkpoint(trainer, filepath)
            checkpoint_receipt(Path(filepath), trainer.lightning_module, int(trainer.global_step))

    class StopOnRequest(Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if (root / "STOP_REQUESTED").exists():
                trainer.should_stop = True

    checkpoint = JointCheckpoint(dirpath=str(root / "checkpoints"), filename="joint-{step:06d}",
                                 auto_insert_metric_name=False, save_top_k=-1, save_last=False,
                                 every_n_train_steps=SAVE_EVERY, save_weights_only=False)
    health = joint_health(root)
    trainer = Trainer(
        accelerator="gpu", devices=1, num_nodes=1, strategy=DDPStrategy(find_unused_parameters=True),
        precision="bf16-mixed", max_steps=STEPS, max_time=timedelta(hours=23, minutes=15),
        accumulate_grad_batches=1, use_distributed_sampler=False,
        logger=CSVLogger(save_dir=str(root), name="metrics"),
        callbacks=[checkpoint, StopOnRequest(), health], enable_progress_bar=False,
        enable_checkpointing=True, num_sanity_val_steps=0, gradient_clip_val=1.0,
        gradient_clip_algorithm="norm", log_every_n_steps=10, default_root_dir=str(root),
    )
    datamodule = DATASETS.build(Config(config["data"]))
    model = MIMODEL.build(Config(config["model"]))
    model.bind_joint_run(identity, receipt["optimizer"])
    try:
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=None)
        step = int(trainer.global_step)
        if not 1 <= step <= STEPS:
            raise RuntimeError("Training did not complete a valid optimizer step")
        path = root / "checkpoints" / f"joint-{step:06d}-graceful.ckpt"
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        trainer.save_checkpoint(str(path), weights_only=False)
        final = checkpoint_receipt(path, model, step)
        write_json(root / "final_training_receipt.json", {
            "schema": "xr1_joint_final_training_state_v1", "completed_target": step == STEPS,
            "first64_accepted": health.startup_accepted, "steps": step, "target_steps": STEPS,
            "checkpoint": str(path), "checkpoint_sha256": final["checkpoint_sha256"],
            "slurm_job_id": os.environ["SLURM_JOB_ID"], "slurm_accounting_status": "requires_sacct_after_job",
        })
        return 0 if step == STEPS and health.startup_accepted else 2
    finally:
        loader = trainer.train_dataloader
        if loader is not None:
            shutdown_loader(loader, getattr(loader, "_iterator", None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", default=os.environ.get("XR1_NEW_AUDIT_DIR"))
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if not args.audit:
        parser.error("--audit or XR1_NEW_AUDIT_DIR is required")
    root, directory, config, receipt = prepare(args.audit, args.run_root)
    path = directory / PREFLIGHT
    if args.validate_only:
        print("JOINT_CPU_PREFLIGHT_SHA256=" + write_json(path, receipt), flush=True)
        return 0
    checked_file(path, os.environ["XR1_JOINT_PREFLIGHT_SHA256"])
    if read_receipt(path, receipt["schema"]) != receipt:
        raise ValueError("Launch does not match the finalized CPU preflight")
    return train(root, directory, config, receipt)


if __name__ == "__main__":
    sys.exit(main())
