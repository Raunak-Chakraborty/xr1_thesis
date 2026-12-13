"""Semantic dispatch for isolated joint artifacts and explicitly trusted TCP files."""
from __future__ import annotations

import json

from mibot.utils.doosan_action_contract import (
    BASE_COMMIT, JOINT, LANGUAGE, RELEASED_BASE, SELECTED, TCP, canonical_json, checked_file, require_sha,
    sha256, validate_action_contract,
)

JOINT_SCHEMA = "xr1_joint_last1_full_training_state_v1"
RECEIPT_SCHEMA = "xr1_action_checkpoint_dispatch_v1"


def reject_expanded_joint_checkpoint(checkpoint):
    if "xr1_joint_expanded_v2" in checkpoint or "xr1_joint_fk_from12k_v1" in checkpoint:
        raise ValueError("Joint expanded checkpoints require the versioned joint evaluator")


def dispatch_checkpoint(path, *, representation, receipt_path, approved_receipt_sha256,
                        legacy_loader=None, joint_loader=None):
    """Call a loader only after the trusted file receipt proves matching semantics."""
    receipt = json.loads(checked_file(receipt_path, approved_receipt_sha256).read_bytes())
    if (representation not in (JOINT, TCP) or receipt.get("schema") != RECEIPT_SCHEMA
            or receipt.get("representation") != representation):
        raise ValueError("Checkpoint representation mismatch")
    if representation == JOINT:
        validate_action_contract(receipt.get("action_contract"))
        validate_run_identity(receipt["identity"])
        if receipt["identity"]["action_contract"] != receipt["action_contract"] or joint_loader is None:
            raise ValueError("Incomplete joint dispatch identity")
        return joint_loader(checked_file(path, receipt["checkpoint_sha256"]), receipt)
    if legacy_loader is None or receipt.get("historical_provenance") != "verified_job6271818_tcp":
        raise ValueError("Legacy TCP requires explicit verified historical provenance")
    checked_file(path, receipt["checkpoint_sha256"])
    return legacy_loader(path)


def validate_run_identity(identity):
    validate_action_contract(identity["action_contract"])
    if (identity["baseline_commit"] != BASE_COMMIT or identity["source_commit"] == BASE_COMMIT
            or identity["language_sha256"] != LANGUAGE or identity["released_base_sha256"] != RELEASED_BASE):
        raise ValueError("Checkpoint starting model or source identity mismatch")
    if len(identity["source_commit"]) != 40 or any(c not in "0123456789abcdef" for c in identity["source_commit"]):
        raise ValueError("Invalid joint implementation commit")
    for key in ("effective_config_sha256", "experiment_sha256", "routing_sha256", "optimizer_qualification_sha256"):
        require_sha(identity[key])


def validate_partial_tensors(state, parameters, *, tensor_values=True):
    import torch

    if not isinstance(state, dict) or set(state) != set(parameters):
        raise ValueError("Joint partial checkpoint selected key inventory mismatch")
    for name, value in state.items():
        if (not isinstance(value, torch.Tensor) or value.dtype != torch.float32
                or value.shape != parameters[name].shape or (tensor_values and not torch.isfinite(value).all())):
            raise ValueError(f"Invalid joint partial tensor: {name}")


def validate_joint_checkpoint(checkpoint, identity, *, parameters, optimizer_spec, replay_contract,
                              tensor_values=True):
    """Validate joint partial masters and full training state without accepting resume."""
    import math

    from mibot.models.runner.doosan_fresh_runner import cosine_factor
    from mibot.utils.doosan_replay import validate_cursor

    validate_run_identity(identity)
    meta = checkpoint.get("xr1_joint_training", {})
    inventory = {
        "initialization": "released_pretrained_only", "pretrained_sha256": RELEASED_BASE,
        "language_sha256": LANGUAGE, "last_n": 1, "trainable_tensor_count": 45,
        "trainable_parameter_count": 141_255_168, "selected_keys_sha256": SELECTED,
    }
    if (meta.get("schema") != JOINT_SCHEMA or meta.get("identity") != identity
            or meta.get("selected_inventory") != inventory or meta.get("optimizer_kind") != "hybrid_muon"
            or meta.get("resume_bitwise_qualified") is not False):
        raise ValueError("Joint checkpoint identity mismatch")
    step = checkpoint["global_step"]
    if type(step) is not int or step < 1:
        raise ValueError("Invalid checkpoint step")
    if checkpoint.get("joint_replay_contract") != replay_contract:
        raise ValueError("Joint replay contract mismatch")
    validate_cursor(checkpoint["joint_replay"], replay_contract, checkpoint_step=step, resumable=False)
    state = checkpoint["state_dict"]
    if len(parameters) != 45 or sha256("\n".join(sorted(parameters)).encode()) != SELECTED:
        raise ValueError("Joint partial checkpoint selected key inventory mismatch")
    if sum(t.numel() for t in parameters.values()) != 141_255_168:
        raise ValueError("Joint partial checkpoint selected element count mismatch")
    validate_partial_tensors(state, parameters, tensor_values=tensor_values)
    optimizers, schedulers = checkpoint["optimizer_states"], checkpoint["lr_schedulers"]
    if (len(optimizers) != 1 or len(schedulers) != 1 or schedulers[0].get("last_epoch") != step
            or not checkpoint.get("loops")):
        raise ValueError("Missing or inconsistent full training state")
    validate_optimizer_state(optimizers[0], optimizer_spec, parameters, step, tensor_values=tensor_values)
    factor = cosine_factor(step, 500, replay_contract["data_horizon"])
    groups = optimizers[0]["param_groups"]
    lrs = schedulers[0]["_last_lr"]
    if len(lrs) != len(groups):
        raise ValueError("Incomplete scheduler learning rates")
    for group, lr in zip(groups, lrs, strict=True):
        initial = optimizer_spec["groups"][group["group_name"]]["initial_lr"]
        if group["initial_lr"] != initial or group["lr"] != lr or not math.isclose(lr, initial * factor):
            raise ValueError("Optimizer and scheduler learning rates disagree")
    return step


def validate_optimizer_state(saved, spec, parameters, step, *, tensor_values=True):
    import torch

    groups = saved["param_groups"]
    expected = spec["groups"]
    if [g["group_name"] for g in groups] != spec["group_order"]:
        raise ValueError("Optimizer parameter group order mismatch")
    actual_names = spec["parameter_names"]
    seen = set()
    for group in groups:
        name = group["group_name"]
        expected_group = expected[name]
        if set(group) - {"params", "lr", "initial_lr", "step"} != set(expected_group["settings"]):
            raise ValueError(f"Unexpected optimizer group fields: {name}")
        for key, value in expected_group["settings"].items():
            current = json.loads(json.dumps(group[key]))
            if current != value:
                raise ValueError(f"Optimizer group setting mismatch: {name}/{key}")
        if expected_group["group_step"] and group.get("step") != step:
            raise ValueError(f"Optimizer group step mismatch: {name}")
        for identifier, param_name in zip(group["params"], actual_names[name], strict=True):
            if identifier in seen:
                raise ValueError("Duplicate optimizer parameter state")
            seen.add(identifier)
            entry = saved["state"][identifier]
            if set(entry) != set(expected_group["state"]):
                raise ValueError(f"Unexpected optimizer state fields: {param_name}")
            for key, desc in expected_group["state"].items():
                item = entry[key]
                if desc["kind"] == "tensor":
                    shape = parameters[param_name].shape if desc["shape"] == "parameter" else ()
                    if (not isinstance(item, torch.Tensor) or item.shape != shape
                            or str(item.dtype) != desc["dtype"] or (tensor_values and not torch.isfinite(item).all())):
                        raise ValueError(f"Invalid optimizer state tensor: {param_name}/{key}")
                elif type(item).__name__ != desc["kind"]:
                    raise ValueError(f"Invalid optimizer state value: {param_name}/{key}")
                if desc["step"] and (item.item() if isinstance(item, torch.Tensor) else item) != step:
                    raise ValueError(f"Optimizer state step mismatch: {param_name}/{key}")
    if seen != set(saved["state"]) or len(seen) != len(parameters):
        raise ValueError("Optimizer states do not match selected parameters")


def load_joint_checkpoint(path, receipt, *, configured_runner, expected_identity, optimizer_spec):
    """Restore onto a verified released-base runner via a matching dispatch receipt."""
    import torch

    if (receipt.get("representation") != JOINT or receipt.get("identity") != expected_identity
            or configured_runner.joint_identity != expected_identity
            or sha256(canonical_json(optimizer_spec)) != expected_identity["optimizer_qualification_sha256"]
            or {k: v for k, v in configured_runner._optimizer_spec.items() if k != "parameter_names"} != optimizer_spec):
        raise ValueError("Joint restore identity mismatch")
    checkpoint = torch.load(checked_file(path, receipt["checkpoint_sha256"]),
                            map_location="cpu", mmap=True, weights_only=False)
    if checkpoint["global_step"] != receipt["global_step"]:
        raise ValueError("Joint restore step differs from dispatch receipt")
    parameters = {n: p for n, p in configured_runner.named_parameters() if p.requires_grad}
    validate_joint_checkpoint(checkpoint, expected_identity, parameters=parameters,
                              optimizer_spec=configured_runner._optimizer_spec,
                              replay_contract=configured_runner._replay_contract)
    configured_runner.load_state_dict(checkpoint["state_dict"])
    return configured_runner


def validate_joint_resume(*args, **kwargs):
    raise ValueError("Joint resume is pending qualification; only a fresh launch is supported")
