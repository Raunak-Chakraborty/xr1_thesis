"""Full-state joint checkpoint validation and persistent offline restoration."""
import hashlib
import math

import numpy as np
import torch

from mibot.utils import joint_expanded_contract as c
from mibot.utils.tcp_expanded_checkpoint import PersistentExpandedRestore, validate_expanded_state

META_KEY = "xr1_joint_expanded_v2"
RNG_KEY = "xr1_joint_expanded_rng"
ORDER_KEY = "xr1_joint_expanded_optimizer_order"
TENSOR_HASHES = "xr1_joint_expanded_tensor_sha256"


def binding(recipe, report, config_hash):
    action = c.validate_action(recipe["action_contract"])
    c.require(recipe["policy"] == report["policy"] == c.PRIMARY
              and recipe["schema"] == "xr1-joint-expanded-recipe-v2" and recipe["experiment"] == c.EXPERIMENT
              and recipe["effective_config_sha256"] == config_hash and recipe["async_train"] is False
              and recipe["base_sha256"] == c.BASE_SHA and recipe["endpoint"] == c.ENDPOINT
              and recipe["source_sha256"] == action["source_manifest_sha256"],
              "Joint checkpoint requires audited effective configuration")
    return dict(schema=c.CHECKPOINT_SCHEMA, experiment=c.EXPERIMENT, policy=c.PRIMARY, action_contract=action,
                recipe_sha256=c.digest(recipe), source_sha256=recipe["source_sha256"], effective_config_sha256=config_hash,
                base_sha256=c.BASE_SHA, architecture_sha256=recipe["model_architecture_sha256"],
                optimizer_contract_sha256=recipe["optimizer_contract_sha256"], async_train=False,
                selected_keys_sha256=report["selected_keys_sha256"], inventory_sha256=report["inventory_sha256"],
                routing_sha256=report["routing_sha256"], resume_qualified=False)


def tensor_checksums(state):
    result = {}
    for name, value in state.items():
        c.require(value.dtype == torch.float32 and value.is_contiguous(), f"Invalid selected FP32 master: {name}")
        sha = hashlib.sha256()
        for block in value.detach().view(-1).split(1 << 20):
            view = block.cpu().numpy()
            c.require(np.isfinite(view).all(), f"Nonfinite selected FP32 master: {name}")
            sha.update(memoryview(view).cast("B"))
        result[name] = sha.hexdigest()
    return result


def validate_checkpoint(checkpoint, expected, report, *, inspect_optimizer=True,
                        names_by_group=None, optimizer_spec=None, check_values=True, cuda_rng_devices=1):
    c.require(expected.get("schema") == c.CHECKPOINT_SCHEMA and expected.get("experiment") == c.EXPERIMENT
              and "xr1_tcp_expanded" not in checkpoint and "xr1_joint_training" not in checkpoint,
              "Incompatible joint checkpoint semantics")
    c.validate_action(expected["action_contract"])
    if optimizer_spec is not None:
        c.require(c.digest(optimizer_spec) == expected["optimizer_contract_sha256"], "Checkpoint optimizer contract drift")
        ordered = dict(optimizer_spec["parameter_order"])
        c.require(names_by_group is None or list(names_by_group.items()) == list(ordered.items()),
                  "Live optimizer parameter order differs from CPU qualification")
        names_by_group = ordered
    step = validate_expanded_state(
        checkpoint, expected, report, meta_key=META_KEY, rng_key=RNG_KEY, optimizer_order_key=ORDER_KEY,
        inspect_optimizer=inspect_optimizer, names_by_group=names_by_group, check_values=check_values,
        cuda_rng_devices=cuda_rng_devices,
    )
    hashes = checkpoint[TENSOR_HASHES]
    c.require(set(hashes) == set(checkpoint["state_dict"]), "Missing selected tensor checksums")
    for value in hashes.values():
        c.require_sha(value)
    if check_values:
        c.require(hashes == tensor_checksums(checkpoint["state_dict"]), "Selected master tensor bytes changed")
    if inspect_optimizer and optimizer_spec is not None:
        from mibot.models.runner.doosan_fresh_runner import cosine_factor

        lr_state = checkpoint["lr_schedulers"][0]
        groups = checkpoint["optimizer_states"][0]["param_groups"]
        for group, original, lr in zip(groups, optimizer_spec["groups"], lr_state["_last_lr"], strict=True):
            actual = {k: v for k, v in group.items() if k not in ("params", "step", "initial_lr", "lr")}
            fixed = {k: v for k, v in original.items() if k != "lr"}
            c.require(c.digest(actual) == c.digest(fixed) and group["initial_lr"] == original["lr"]
                      and group["lr"] == lr and math.isclose(lr, original["lr"] * cosine_factor(step, 500, c.STEPS)),
                      "Checkpoint optimizer defaults or scheduler rates differ")
    return step


class PersistentJointRestore(PersistentExpandedRestore):
    def __init__(self, base_factory, device, model_inventory=None, *, optimizer_spec=None, cuda_rng_devices=1):
        def validate(checkpoint, expected, report, **kwargs):
            return validate_checkpoint(checkpoint, expected, report, optimizer_spec=optimizer_spec,
                                       cuda_rng_devices=cuda_rng_devices, **kwargs)

        super().__init__(base_factory, device, model_inventory, validator=validate)
