"""Exact freeze policy, audit inventory and unchanged Hybrid Muon backend."""
import hashlib
import inspect
import json
from collections import defaultdict

import torch

from mibot.utils.doosan_fresh_optimizer import (
    BACKEND, _NO_DECAY, create_motion_optimizer, route_last_n,
)
from mibot.utils.doosan_last_n import apply_last_n_policy
from mibot.utils.tcp_expanded_contract import PRIMARY, digest

STATE = "state_projector_choice"
ACTION = "action_projector_choice"
SCORE = "score_projector_choice"
MERGER = "vlm.model.visual.merger"
NORM = "vlm.model.language_model.norm"
DIT2 = "dit.layers.34"
BASE_BLOCKS = ("vlm.model.visual.blocks.23", "vlm.model.language_model.layers.35", "dit.layers.35")
BASE_ROOTS = BASE_BLOCKS + (
    "state_projector", "action_projector", "action_output_layer", "t_embedder", "t_projector", "sink",
)
POLICIES = {
    "last1_original": (),
    "last1_conditioning": (STATE, MERGER),
    "last1_conditioning_dit2": (STATE, MERGER, DIT2),
    "last1_auxiliary": (STATE, ACTION, SCORE),
    "last1_expanded": (STATE, ACTION, SCORE, MERGER, NORM),
    PRIMARY: (STATE, ACTION, SCORE, MERGER, NORM, DIT2),
}
BASE_KEYS_SHA = "b628108cb91afc9eb570235952f9cdf670bdc73f6135e0c146f44f7b69f4a134"
BASE_ROUTING_SHA = "6d9a2375435b6c7f175cc03dfd6971cb13de081fba2b2c06d830e37457891ecf"


def key_digest(names):
    return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()


def within(name, root):
    return name.startswith(root + ".")


def names_for(names, policy):
    roots = BASE_ROOTS + POLICIES[policy]
    chosen = set()
    for root in roots:
        members = {name for name in names if within(name, root)}
        if not members:
            raise RuntimeError(f"No parameters in approved module {root}")
        chosen.update(members)
    return chosen


def apply_policy(model, policy):
    original = set(apply_last_n_policy(model, 1)["trainable_names"])
    params = dict(model.named_parameters(remove_duplicate=False))
    if original != names_for(params, "last1_original"):
        raise RuntimeError("Historical Last-1 source selection differs from the exact policy")
    expected = names_for(params, policy)
    via_modules = set(original)
    for root in POLICIES[policy]:
        module = model.get_submodule(root)
        via_modules.update(f"{root}.{name}" for name, _ in module.named_parameters())
        module.requires_grad_(True)
    enabled = {name for name, param in params.items() if param.requires_grad}
    if enabled != expected or enabled != via_modules or len({id(params[n]) for n in enabled}) != len(enabled):
        raise RuntimeError("Policy does not select exactly one name for every enabled parameter")
    return enabled


def routing_group(name, shape, *, penultimate):
    if len(shape) == 2 and any(within(name, root) for root in BASE_BLOCKS + ((DIT2,) if penultimate else ())):
        return "muon_hidden_matrix"
    if len(shape) < 2 or any(marker in ("model." + name).lower() for marker in _NO_DECAY):
        return "adamw_no_decay"
    return "adamw_decay"


def describe_policy(parameters, policy, *, total_elements, aliases):
    """Use shapes from the model or read-only released checkpoint metadata."""
    selected = names_for(parameters, policy)
    if any(selected.intersection(group) for group in aliases):
        raise RuntimeError("Selected policy intersects a tied/shared parameter")
    rows = []
    for name in sorted(selected):
        shape = list(parameters[name].shape)
        rows.append(dict(name="model." + name, shape=shape, elements=parameters[name].numel(),
                         dtype="float32", group=routing_group(name, shape, penultimate=DIT2 in POLICIES[policy])))
    groups = {name: sum(row["elements"] for row in rows if row["group"] == name)
              for name in ("muon_hidden_matrix", "adamw_decay", "adamw_no_decay")}
    total = sum(groups.values())
    state = 4 * (groups["muon_hidden_matrix"] + 2 * (total - groups["muon_hidden_matrix"]))
    # Approximate single-matrix polynomials and same-sized intermediates plus
    # FP32 rollout/AdamW scratch. Backend allocation and DDP are measured separately.
    muon_temp = max((16 * row["elements"] + 16 * min(row["shape"]) ** 2
                     for row in rows if row["group"] == "muon_hidden_matrix"), default=0)
    adam_temp = max((12 * row["elements"] for row in rows if row["group"] != "muon_hidden_matrix"), default=0)
    return dict(policy=policy, rows=rows, tensors=len(rows), elements=total, all_parameter_elements=total_elements,
                selected_keys_sha256=key_digest(row["name"] for row in rows),
                inventory_sha256=digest(rows),
                routing_sha256=digest([(row["name"], row["group"], row["shape"]) for row in rows]),
                group_elements=groups, aliases=aliases, trainable_fp32_bytes=4 * total,
                frozen_bf16_bytes=2 * (total_elements - total), gradients_fp32_bytes=4 * total,
                optimizer_state_tensor_bytes_estimate=state,
                optimizer_temporary_bytes_estimate=max(muon_temp, adam_temp),
                checkpoint_payload_bytes_estimate=4 * total + state,
                ddp_gradient_bucket_bytes_allowance=4 * total,
                activation_bytes=None, backend=BACKEND)


def inventories(model):
    params = dict(model.named_parameters(remove_duplicate=False))
    by_id = defaultdict(list)
    for name, param in params.items():
        by_id[id(param)].append(name)
    aliases = sorted(sorted(group) for group in by_id.values() if len(group) > 1)
    total = sum(p.numel() for p in model.parameters())
    reports = {policy: describe_policy(params, policy, total_elements=total, aliases=aliases) for policy in POLICIES}
    verify_original(reports["last1_original"])
    return reports


def verify_original(report):
    if (report["selected_keys_sha256"], report["routing_sha256"], report["elements"]) != (
            BASE_KEYS_SHA, BASE_ROUTING_SHA, 141255168):
        raise RuntimeError("Inventory differs from the archived Last-1 policy or routing")


def promote_selected(model, selected):
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in selected:
                if param.dtype not in (torch.float32, torch.bfloat16):
                    raise RuntimeError(f"Unexpected selected dtype for {name}: {param.dtype}")
                param.data = param.detach().float().contiguous()
            elif param.dtype != torch.bfloat16:
                raise RuntimeError(f"Expected BF16 frozen parameter {name}")


def build_optimizer(named, policy, report, *, adamw_lr=2e-5, muon_lr=7.5e-5):
    named = list(named)
    last_n = 2 if DIT2 in POLICIES[policy] else 1
    groups, actual = route_last_n(named, last_n=last_n)
    params = {name: param for name, param in named if param.requires_grad}
    expected = {row["name"]: row for row in report["rows"]}
    if set(params) != set(expected) or actual["sha256"] != report["routing_sha256"]:
        raise RuntimeError("Hybrid Muon routing changed")
    for group, members in groups.items():
        if [id(p) for p in members] != [id(p) for name, p in named if
                                       name in expected and expected[name]["group"] == group]:
            raise RuntimeError(f"Optimizer partition mismatch: {group}")
    optimizer, actual = create_motion_optimizer(named, last_n=last_n, kind="hybrid_muon",
                                                adamw_lr=adamw_lr, muon_lr=muon_lr)
    if actual["sha256"] != report["routing_sha256"]:
        raise RuntimeError("Optimizer factory changed routing")
    return optimizer


def optimizer_contract(optimizer):
    return {
        "backend": BACKEND,
        "backend_source_sha256": hashlib.sha256(inspect.getsource(type(optimizer)).encode()).hexdigest(),
        "defaults": json.loads(json.dumps(optimizer.defaults)),
        "groups": [{k: json.loads(json.dumps(v)) for k, v in g.items() if k != "params"}
                   for g in optimizer.param_groups],
    }


def released_inventories(path):
    """Read only tensor metadata from the hash-verified released archive."""
    raw = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if set(raw) != {"module"}:
        raise RuntimeError("Released archive schema changed")
    params = {}
    storage_ranges = defaultdict(list)
    for name, value in raw["module"].items():
        if not name.startswith("model.") or not value.is_contiguous() or value.dtype != torch.bfloat16:
            raise RuntimeError(f"Unexpected released tensor {name}")
        name = name.removeprefix("model.")
        params[name] = value
        start = value.storage_offset() * value.element_size()
        stop = start + value.numel() * value.element_size()
        storage_ranges[value.untyped_storage()._cdata].append((start, stop, name))
    aliases, total = [], 0
    for ranges in storage_ranges.values():
        for index, (start, stop, name) in enumerate(sorted(ranges)):
            if index and start < previous_stop:
                if (start, stop) != (previous_start, previous_stop):
                    raise RuntimeError("Released checkpoint has partial parameter storage alias")
                group.append(name)
                continue
            group = [name]
            aliases.append(group)
            total += params[name].numel()
            previous_start, previous_stop = start, stop
    aliases = sorted(sorted(group) for group in aliases if len(group) > 1)
    reports = {policy: describe_policy(params, policy, total_elements=total, aliases=aliases) for policy in POLICIES}
    verify_original(reports["last1_original"])
    return reports


def ordered_optimizer_contract(optimizer, named):
    """Record live parameter slots in addition to the qualified defaults."""
    names = {id(p): n for n, p in named if p.requires_grad}
    order = [[group["group_name"], [names[id(p)] for p in group["params"]]]
             for group in optimizer.param_groups]
    return {**optimizer_contract(optimizer), "parameter_order": order}
