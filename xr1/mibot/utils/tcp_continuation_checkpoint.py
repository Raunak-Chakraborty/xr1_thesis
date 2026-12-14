"""Master-weight warm start and provenance-bound compact checkpoints."""
import hashlib
from collections import Counter

import torch

from mibot.utils import tcp_continuation_contract as c
from mibot.utils.tcp_expanded_checkpoint import validate_optimizer_state, validate_selected
from mibot.utils.tcp_expanded_policy import BASE_KEYS_SHA, BASE_ROUTING_SHA

p = c.parent


def tensor_hash(value):
    storage = value.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(memoryview(storage)).hexdigest()


def verify_policy(report):
    routes = Counter(r["group"] for r in report["rows"])
    p.require((report["policy"], report["tensors"], report["elements"], report["selected_keys_sha256"],
               report["routing_sha256"], dict(routes)) == (
                   c.POLICY, 45, 141255168, BASE_KEYS_SHA, BASE_ROUTING_SHA,
                   {"muon_hidden_matrix": 17, "adamw_decay": 10, "adamw_no_decay": 18}),
              "Historical Last1 inventory drift")


def restore_masters(named, state, rows):
    validate_selected(state, rows)
    expected = {}
    with torch.no_grad():
        for name, value in state.items():
            dest = named[name]
            p.require(dest.dtype == torch.float32 and dest.requires_grad and dest.shape == value.shape,
                      f"Master must be promoted before parent copy: {name}")
            expected[name] = dict(sha256=tensor_hash(value), bytes=value.numel() * value.element_size())
            dest.copy_(value)
            p.require(tensor_hash(dest) == expected[name]["sha256"], f"Parent FP32 bytes differ: {name}")
    return expected


def binding(recipe, report):
    return dict(schema=c.SCHEMA, recipe_sha256=p.digest(recipe), run_id=recipe["run_id"],
                source_sha256=recipe["source_sha256"], parent_commit=p.PARENT, parent_step=c.PARENT_STEP,
                parent_sha256=p.MUON48_SHA, base_sha256=p.BASE_SHA, semantics=c.SEMANTICS, normalizations=p.NORM,
                position_sha256=recipe["position_sha256"], global_sha256=recipe["global_sha256"],
                objective=c.VARIANTS[recipe["run_id"]], policy=c.POLICY,
                inventory_sha256=report["inventory_sha256"], routing_sha256=report["routing_sha256"])


def validate_checkpoint(checkpoint, recipe, report, *, production=True, check_values=True):
    p.require(checkpoint.get(c.META) == binding(recipe, report), "Wrong checkpoint run, source, parent, or TCP semantics")
    step = checkpoint["global_step"]
    p.require(type(step) is int and 1 <= step <= c.STEPS
              and checkpoint["cursor"] == dict(parent_step=c.PARENT_STEP, local_step=step,
                                                exposure_step=c.PARENT_STEP + step, draws=step * c.BATCH)
              and checkpoint["qualification"] == ("production" if production else "cpu_probe"),
              "Checkpoint cursor or qualification type mismatch")
    c.verify_calibration(checkpoint["calibration"], step, recipe, cpu_probe=not production)
    validate_selected(checkpoint["state_dict"], report["rows"], check_values=check_values)
    p.require({"optimizer", "optimizer_order", "scheduler"} <= checkpoint.keys(),
              "Continuation checkpoint is missing fresh optimizer or scheduler state")
    order = checkpoint["optimizer_order"]
    names = {name: group for group, members in order for name in members}
    p.require(names == {row["name"]: row["group"] for row in report["rows"]}
              and sum(len(members) for _, members in order) == len(names)
              and checkpoint["scheduler"]["last_epoch"] == step, "Saved optimizer or scheduler cursor differs")
    current = checkpoint["optimizer"]
    baseline = recipe.get("optimizer_contract", {}).get("groups")
    if baseline is not None:
        immutable = [{k: v for k, v in group.items() if k not in ("params", "step", "initial_lr", "lr")}
                     | {"lr": group["initial_lr"]} for group in current["param_groups"]]
        p.require(p.digest(immutable) == p.digest(baseline), "Saved optimizer defaults differ")
    validate_optimizer_state(current, dict(order), report["rows"], step, check_values=check_values)
    return step
