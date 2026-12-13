"""Versioned compact checkpoint validation and offline schema dispatch."""
import math

import torch

from mibot.utils import joint_fk_contract as c
from mibot.utils.cosine_warmup import cosine_factor
from mibot.utils.joint_expanded_checkpoint import META_KEY as OLD_KEY, tensor_checksums
from mibot.utils.tcp_expanded_checkpoint import PersistentExpandedRestore, validate_optimizer_state, validate_selected

META_KEY = "xr1_joint_fk_from12k_v1"
SCHEMA = "xr1-joint-fk-lightning-v1"


def binding(recipe, report, config, parent_recipe, optimizer):
    fields = ("selected_keys_sha256", "inventory_sha256", "routing_sha256")
    c.parent.require((report["tensors"], report["elements"]) == (75, 245234944)
                     and report["policy"] == c.parent.PRIMARY, "Wrong selected inventory")
    c.parent.require(recipe["effective_config_sha256"] == config, "Wrong child effective configuration binding")
    return dict(schema=SCHEMA, experiment=c.EXPERIMENT, policy=report["policy"],
                recipe_sha256=c.parent.digest(recipe), source_sha256=recipe["source_sha256"],
                common_sha256=recipe["common_sha256"], run_id=recipe["run_id"],
                variant=recipe["variant"], objective=recipe["objective"],
                base_sha256=c.parent.BASE_SHA, parent_checkpoint_sha256=c.PARENT_SHA,
                architecture_sha256=parent_recipe["model_architecture_sha256"],
                action_contract=c.parent.validate_action(recipe["action_contract"]),
                effective_config_sha256=config, segment_sha256=recipe["files"]["segment_draws.npy"],
                optimizer_contract_sha256=c.parent.digest(optimizer), resume_qualified=False,
                **{name: report[name] for name in fields})


def validate_checkpoint(checkpoint, expected, report, *, optimizer_spec, inspect_optimizer=True,
                        check_values=True, cuda_rng_devices=1):
    require = c.parent.require
    require(checkpoint.get(META_KEY) == expected and expected["schema"] == SCHEMA
            and expected["policy"] == report["policy"]
            and not any(k in checkpoint for k in (OLD_KEY, "xr1_tcp_expanded", "xr1_joint_training")),
            "Wrong continuation checkpoint binding")
    step = checkpoint["global_step"]
    require(type(step) is int and 1 <= step <= c.STEPS and checkpoint["joint_fk_cursor"] == c.cursor(step),
            "Wrong continuation cursor")
    require(c.parent.digest(optimizer_spec) == expected["optimizer_contract_sha256"], "Wrong optimizer contract")
    state = checkpoint["state_dict"]
    validate_selected(state, report["rows"], check_values=False)
    hashes = checkpoint["joint_fk_tensor_sha256"]
    require(hashes.keys() == state.keys(), "Incomplete selected master checksums")
    for checksum in hashes.values():
        c.parent.require_sha(checksum)
    if check_values:
        require(tensor_checksums(state) == hashes, "Selected master bytes changed")
    order = optimizer_spec["parameter_order"]
    require(checkpoint["joint_fk_optimizer_order"] == order, "Wrong ordered optimizer routing")
    rng = checkpoint["joint_fk_rng"]
    require(set(rng) == {"python", "numpy", "torch", "cuda"} and len(rng["cuda"]) == cuda_rng_devices
            and isinstance(rng["python"], tuple) and len(rng["python"]) == 3
            and isinstance(rng["numpy"], tuple) and len(rng["numpy"]) == 5
            and all(isinstance(t, torch.Tensor) and t.dtype == torch.uint8 and t.ndim == 1 and t.numel()
                    for t in (rng["torch"], *rng["cuda"])), "Wrong continuation RNG state")
    sched, opt = checkpoint["lr_schedulers"], checkpoint["optimizer_states"]
    progress = checkpoint["loops"]["fit_loop"]["epoch_loop.automatic_optimization.optim_progress"]
    require(len(sched) == len(opt) == 1 and sched[0]["last_epoch"] == step
            and progress["optimizer"]["step"]["total"]["completed"] == step, "Invalid optimizer/scheduler/loop counters")
    if inspect_optimizer:
        validate_optimizer_state(opt[0], dict(order), report["rows"], step, check_values=check_values)
        for group, original, lr in zip(opt[0]["param_groups"], optimizer_spec["groups"],
                                       sched[0]["_last_lr"], strict=True):
            actual = {k: v for k, v in group.items() if k not in ("params", "step", "initial_lr", "lr")}
            fixed = {k: v for k, v in original.items() if k != "lr"}
            require(c.parent.digest(actual) == c.parent.digest(fixed) and group["initial_lr"] == original["lr"]
                    and group["lr"] == lr and math.isclose(lr, original["lr"] * cosine_factor(step, c.WARMUP, c.STEPS)),
                    "Wrong continuation LR or optimizer settings")
    return step


def restore_validator(checkpoint, expected, report, *, optimizer_spec, **kwargs):
    from mibot.utils.joint_expanded_checkpoint import validate_checkpoint as old
    if expected["schema"] == SCHEMA and META_KEY in checkpoint:
        return validate_checkpoint(checkpoint, expected, report, optimizer_spec=optimizer_spec, **kwargs)
    if expected["schema"] == c.parent.CHECKPOINT_SCHEMA and OLD_KEY in checkpoint and META_KEY not in checkpoint:
        return old(checkpoint, expected, report, optimizer_spec=optimizer_spec, **kwargs)
    raise ValueError("Checkpoint schema does not match expected restoration")


class PersistentContinuationRestore(PersistentExpandedRestore):
    """Reuse the released inference model when parent and child semantics agree."""
    def __init__(self, base_factory, device, model_inventory=None, *, cuda_rng_devices=1):
        super().__init__(base_factory, device, model_inventory)
        self.cuda_rng_devices = cuda_rng_devices

    def switch(self, checkpoint, expected, policy_report, *, optimizer_spec):
        semantic_identity = c.parent.digest(expected["action_contract"])
        if self.model is not None and self.semantic_identity != semantic_identity:
            self.reset()
        self.validator = lambda state, meta, report, **kw: restore_validator(
            state, meta, report, optimizer_spec=optimizer_spec, cuda_rng_devices=self.cuda_rng_devices, **kw)
        model = super().switch(checkpoint, expected, policy_report)
        self.semantic_identity = semantic_identity
        return model
