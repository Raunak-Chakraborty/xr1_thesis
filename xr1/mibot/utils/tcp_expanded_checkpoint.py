"""Full-state compact schema for the expanded policy and its offline evaluator."""
import gc
import types

import torch

from mibot.utils import tcp_expanded_contract as c
from mibot.utils.doosan_replay import make_contract, validate_cursor

META_KEY = "xr1_tcp_expanded"


def replay_contract():
    return make_contract(data_horizon=c.STEPS, batch_size=c.BATCH, world_size=1,
                         sampler_seed=c.SEED, num_workers=c.WORKERS)


def binding(recipe, report, config_hash):
    c.require(recipe["policy"] == report["policy"], "Recipe/policy inventory disagreement")
    c.require(recipe["effective_config_sha256"] == config_hash and recipe["async_train"] is c.ASYNC_TRAIN,
              "Checkpoint requires the audited effective TCP config and explicit async flag")
    return dict(schema=c.CHECKPOINT_SCHEMA, experiment=c.EXPERIMENT, policy=recipe["policy"],
                recipe_sha256=c.digest(recipe), source_sha256=recipe["source_sha256"],
                effective_config_sha256=config_hash, async_train=recipe["async_train"], base_sha256=recipe["base_sha256"],
                schedule_sha256=recipe["schedule_sha256"], normalization_sha256=recipe["normalizations"],
                train_inventory_sha256=recipe["train_inventory_sha256"],
                architecture_sha256=recipe["model_architecture_sha256"],
                trajectory_source_sha256=recipe["trajectory_source_sha256"],
                optimizer_contract_sha256=recipe["optimizer_contract_sha256"],
                selected_keys_sha256=report["selected_keys_sha256"], inventory_sha256=report["inventory_sha256"],
                routing_sha256=report["routing_sha256"], semantics=recipe["semantics"])


def finite(value):
    return all(torch.isfinite(chunk).all().item() for chunk in value.detach().reshape(-1).split(1 << 20))


def validate_selected(state, rows, *, check_values=True):
    expected = {row["name"]: row for row in rows}
    c.require(set(state) == set(expected), "Wrong selected checkpoint key set")
    for name, value in state.items():
        c.require(isinstance(value, torch.Tensor) and value.dtype == torch.float32
                  and list(value.shape) == expected[name]["shape"], f"Wrong selected tensor schema: {name}")
        if check_values:
            c.require(finite(value), f"Nonfinite selected tensor: {name}")


def validate_optimizer_state(current, names_by_group, rows, step, *, check_values):
    expected_shapes = {row["name"]: row["shape"] for row in rows}
    groups = current["param_groups"]
    c.require([g["group_name"] for g in groups] == list(names_by_group), "Optimizer groups changed")
    signatures = set()
    for group in groups:
        group_name = group["group_name"]
        selected = names_by_group[group_name]
        c.require(len(group["params"]) == len(selected) and group["step"] == step
                  and group["use_muon"] == (group_name == "muon_hidden_matrix"), "Optimizer group state changed")
        expected_slots = {"momentum_buffer"} if group["use_muon"] else {"exp_avg", "exp_avg_sq"}
        for idx, name in zip(group["params"], selected, strict=True):
            c.require(idx not in signatures and name in expected_shapes, "Duplicate or unknown optimizer slot")
            signatures.add(idx)
            state = current["state"].get(idx, {})
            c.require(set(state) == expected_slots, f"Optimizer state missing or unsupported for {name}")
            for tensor in state.values():
                c.require(isinstance(tensor, torch.Tensor) and tensor.dtype == torch.float32
                          and list(tensor.shape) == expected_shapes[name], f"Optimizer state shape/dtype: {name}")
                if check_values:
                    c.require(finite(tensor), f"Nonfinite optimizer state for {name}")
    c.require(signatures == set(current["state"]) and len(signatures) == len(expected_shapes),
              "Optimizer state contains incomplete or stale parameters")


def validate_checkpoint(checkpoint, expected, report, *, resumable=False, inspect_optimizer=True,
                        names_by_group=None, check_values=True, cuda_rng_devices=1):
    return validate_expanded_state(checkpoint, expected, report, meta_key=META_KEY,
                                   rng_key="xr1_tcp_rng", optimizer_order_key="xr1_tcp_optimizer_order",
                                   resumable=resumable, inspect_optimizer=inspect_optimizer,
                                   names_by_group=names_by_group, check_values=check_values,
                                   cuda_rng_devices=cuda_rng_devices)


def validate_expanded_state(checkpoint, expected, report, *, meta_key, rng_key, optimizer_order_key,
                            resumable=False, inspect_optimizer=True, names_by_group=None,
                            check_values=True, cuda_rng_devices=1):
    c.require(checkpoint.get(meta_key) == expected and expected["policy"] == report["policy"],
              "Incompatible expanded checkpoint provenance or policy")
    step = checkpoint["global_step"]
    c.require(type(step) is int and 1 <= step <= c.STEPS, "Invalid completed update count")
    validate_selected(checkpoint["state_dict"], report["rows"], check_values=check_values)
    contract = replay_contract()
    c.require(checkpoint["xr1_motion_replay_contract"] == contract, "Wrong data replay contract")
    validate_cursor(checkpoint["xr1_motion_replay"], contract, checkpoint_step=step, resumable=resumable)
    # Lightning runs the step LambdaLR before on_train_batch_end. At that
    # callback the optimizer step is complete, while the batch counter can lag.
    loop = checkpoint["loops"]["fit_loop"]
    progress = loop["epoch_loop.automatic_optimization.optim_progress"]
    c.require(len(checkpoint["optimizer_states"]) == len(checkpoint["lr_schedulers"]) == 1
              and checkpoint["lr_schedulers"][0]["last_epoch"] == step
              and progress["optimizer"]["step"]["total"]["completed"] == step,
              "Missing or incompatible optimizer, scheduler or Lightning loop state")
    rng = checkpoint[rng_key]
    c.require(set(rng) == {"python", "numpy", "torch", "cuda"} and len(rng["cuda"]) == cuda_rng_devices
              and isinstance(rng["python"], tuple) and len(rng["python"]) == 3
              and isinstance(rng["numpy"], tuple) and len(rng["numpy"]) == 5
              and all(isinstance(t, torch.Tensor) and t.dtype == torch.uint8 and t.ndim == 1 and t.numel()
                      for t in (rng["torch"], *rng["cuda"])), "Missing or incompatible RNG state")
    ordered = checkpoint[optimizer_order_key]
    c.require(isinstance(ordered, list) and all(isinstance(row, list) and len(row) == 2 for row in ordered),
              "Missing ordered optimizer routing")
    actual_names = dict(ordered)
    expected_routes = {row["name"]: row["group"] for row in report["rows"]}
    actual_routes = {name: group for group, names in actual_names.items() for name in names}
    c.require(len(ordered) == len(actual_names)
              and sum(map(len, actual_names.values())) == len(actual_routes)
              and actual_routes == expected_routes and
              (names_by_group is None or list(names_by_group.items()) == list(actual_names.items())),
              "Saved ordered optimizer routing differs")
    if inspect_optimizer:
        validate_optimizer_state(checkpoint["optimizer_states"][0], actual_names, report["rows"], step,
                                 check_values=check_values)
    return step


def install_partial_state(runner, rows):
    """Bind the new runner only. The released BaseRunner restored before install."""
    selected = {row["name"] for row in rows}
    original_state_dict = runner.state_dict
    original_load = runner.load_state_dict
    all_keys = set(original_state_dict())
    c.require(selected <= all_keys and selected == {n for n, p in runner.named_parameters() if p.requires_grad},
              "Compact state doesn't match selected parameters")

    def state_dict(self, *args, **kwargs):
        full = original_state_dict(*args, **kwargs)
        c.require(set(full) == all_keys, "Model state inventory drift")
        return {name: full[name] for name in sorted(selected)}

    def load_state_dict(self, state, strict=True, **kwargs):
        validate_selected(state, rows)
        c.require(not kwargs.get("assign"), "Expanded load must preserve parameter identity")
        result = original_load(state, strict=False, **kwargs)
        c.require(set(result.missing_keys) == all_keys - selected and not result.unexpected_keys,
                  "Partial checkpoint load coverage differed")
        return result

    runner.state_dict = types.MethodType(state_dict, runner)
    runner.load_state_dict = types.MethodType(load_state_dict, runner)
    runner.strict_loading = False


class PersistentExpandedRestore:
    """Reuse a model only for a compatible selected inventory and base."""
    def __init__(self, base_factory, device, model_inventory=None, *, validator=validate_checkpoint):
        self.base_factory = base_factory
        self.validator = validator
        if model_inventory is None:
            from mibot.utils.tcp_expanded_policy import inventories
            model_inventory = inventories
        self.model_inventory = model_inventory
        self.device = device
        self.model = None
        self.identity = None

    def reset(self):
        if self.model is not None:
            self.model.to("cpu")
        self.identity = self.model = None
        gc.collect()

    def switch(self, checkpoint, expected, policy_report):
        from mibot.utils.tcp_expanded_policy import promote_selected

        self.validator(checkpoint, expected, policy_report, inspect_optimizer=False)
        identity = (expected["base_sha256"], expected["architecture_sha256"], policy_report["policy"],
                    policy_report["inventory_sha256"], policy_report["selected_keys_sha256"],
                    policy_report["routing_sha256"])
        state = checkpoint["state_dict"]
        if self.identity != identity:
            self.reset()
            model = self.base_factory(expected)
            c.require(self.model_inventory(model)[policy_report["policy"]] == policy_report,
                      "Inference architecture/policy does not match the audited inventory")
            promote_selected(model, {name.removeprefix("model.") for name in state})
            self.model = model.eval().requires_grad_(False).to(self.device)
        model = self.model
        partial = {name.removeprefix("model."): tensor for name, tensor in state.items()}
        result = model.load_state_dict(partial, strict=False)
        c.require(set(result.missing_keys) == set(model.state_dict()) - set(partial) and not result.unexpected_keys,
                  "Persistent restore omitted a selected tensor")
        for name, param in model.named_parameters():
            if name in partial:
                c.require(param.dtype == torch.float32 and all(
                    torch.equal(a.cpu(), b) for a, b in zip(param.detach().reshape(-1).split(1 << 20),
                                                             partial[name].reshape(-1).split(1 << 20), strict=True)),
                          f"Persistent restore retained stale data: {name}")
            else:
                c.require(param.dtype == torch.bfloat16, f"Unexpected frozen inference dtype: {name}")
        self.identity = identity
        return model
