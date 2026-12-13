"""One isolated recipe using the parent training and deterministic replay logic."""
import json
import math
import os
import random

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR

from mibot.models import MIMODEL
from mibot.models.runner.base_runner import BaseRunner
from mibot.models.runner.doosan_compact_runner import DoosanCompactRunner
from mibot.models.runner.doosan_fresh_runner import cosine_factor
from mibot.utils import joint_expanded_contract as c
from mibot.utils.claix_checkpoint import rng_state
from mibot.utils.doosan_replay import checkpoint_cursor
from mibot.utils.io import ACTION_EPS
from mibot.utils.joint_expanded_checkpoint import (
    META_KEY, ORDER_KEY, RNG_KEY, TENSOR_HASHES, binding, tensor_checksums, validate_checkpoint,
)
from mibot.utils.tcp_expanded_checkpoint import install_partial_state
from mibot.utils.joint_expanded_loss import JointEndpointObjective
from mibot.utils.tcp_expanded_policy import (
    apply_policy, build_optimizer, inventories, ordered_optimizer_contract, promote_selected,
)

DIAGNOSTIC_STEPS = (0, 15, 63)


@MIMODEL.register_module()
class DoosanJointExpandedRunner(DoosanCompactRunner):
    def __init__(self, params):
        super().__init__(params)
        self._spec = params["joint_expanded"]
        self.recipe = self._spec["recipe"]
        self.policy_report = self._spec["inventory"]
        c.require(self.recipe["policy"] == c.PRIMARY and self.policy_report["policy"] == c.PRIMARY,
                  "Production training requires the approved primary policy")
        self.checkpoint_binding = binding(self.recipe, self.policy_report, self._spec["effective_config_sha256"])
        self.optimizer_order = {}
        self.startup_gradient_norms = None

    def configure_model(self):
        if hasattr(self, "model"):
            return
        c.require(self._pretrained == str(c.BASE) and self._resume_step == 0,
                  "Only fresh released-base joint training is qualified")
        BaseRunner.configure_model(self)
        c.require((self.model.training_repeat, self.model.num_steps, self.model.action_shape) == (4, 5, (30, 60)),
                  "Model training/inference dimensions changed")
        selected = apply_policy(self.model, c.PRIMARY)
        c.require(inventories(self.model)[c.PRIMARY] == self.policy_report, "Live model inventory changed")
        promote_selected(self.model, selected)
        objective = JointEndpointObjective(self._spec["mean"], self._spec["std"],
                                           maximum=self.recipe["endpoint"]["maximum"])
        c.require(self.model.async_train is self.recipe["async_train"] is c.ASYNC_TRAIN,
                  "Live model async setting differs from the audited joint recipe")
        self.model.endpoint_objective = objective
        install_partial_state(self, self.policy_report["rows"])

    def configure_optimizers(self):
        optimizer = build_optimizer(self.named_parameters(), c.PRIMARY, self.policy_report)
        actual = ordered_optimizer_contract(optimizer, self.named_parameters())
        c.require(actual == self._spec["optimizer_contract"], "Live Muon backend/defaults changed")
        self.selected_parameters = tuple((name, p) for name, p in self.model.named_parameters() if p.requires_grad)
        names = {id(p): "model." + n for n, p in self.selected_parameters}
        self.optimizer_order = {group["group_name"]: [names[id(p)] for p in group["params"]]
                                for group in optimizer.param_groups}
        scheduler = LambdaLR(optimizer, lr_lambda=lambda step: cosine_factor(step, 500, c.STEPS))
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    def training_step(self, batch, batch_idx):
        # Match DoosanCompactRunner's per-(update, rank) seed.
        step = int(self.global_step)
        rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
        c.require(self._resume_step == 0 and 0 <= step < self._replay_contract["data_horizon"]
                  and 0 <= rank < self._replay_contract["world_size"], "Invalid fresh replay step or rank")
        seed = 900100 + 997 * step + rank
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        random.seed(seed)
        np.random.seed(seed % 2**32)

        objective = self.model.endpoint_objective
        objective.step = step
        objective.diagnostic = step in DIAGNOSTIC_STEPS
        self.model.loss_probes = None
        if step < 64:
            with torch.no_grad():
                supervised = batch["action_mask"][..., :7].bool()
                action = batch["action"][..., :7].float()
                raw = torch.where(supervised, action, 0) * (objective.std[..., :7] + ACTION_EPS) + objective.mean[..., :7]
                quiet = supervised[:, :8, :6].all(dim=(1, 2)) & (raw[:, :8, :6].abs() < 1e-8).all(dim=(1, 2))
                grip = raw[..., 6] > 0.5
                gripper_rows = supervised[..., 6]
                release = (gripper_rows[:, 1:] & gripper_rows[:, :-1] & grip[:, 1:] & ~grip[:, :-1]).any(1)
        # XR-1 consumes fields from its input dictionary. Callbacks still need
        # the intact batch, and Lightning's log reduction expects floats.
        output = self.model(dict(batch), return_loss=True)
        losses = torch.stack([value.detach().float() for name, value in output.items()
                              if name == "loss" or name.startswith("loss_")])
        c.require(bool(torch.isfinite(losses).all()), "Nonfinite supervised loss")
        if step < 64:
            output.update(stationary_8row_windows=quiet.sum(), release_transition_windows=release.sum())
        if objective.diagnostic:
            self.audit_loss_gradients(output, self.model.loss_probes)
            self.model.loss_probes = None
        output = {name: value if name == "loss" else value.detach() for name, value in output.items()}
        metrics = {f"train/{name}": value.detach().float() for name, value in output.items()}
        metrics.update({"train/token": float(batch["input_ids"].shape[1]), "lr": self.optimizers().param_groups[0]["lr"]})
        self.log_dict(metrics, on_step=True, on_epoch=False, batch_size=batch["action"].shape[0])
        return output

    def audit_loss_gradients(self, output, probes):
        c.require(probes is not None, "Missing forward diagnostic tensors")
        observed_norms, disconnected = {}, {}
        scale = dict(loss_mse=0.5, loss_freq=self.model.freq_coefficient, loss_l1=0.5, loss_score=0.5,
                     loss_endpoint=self.recipe["endpoint"]["maximum"])
        expected = dict(loss_l1={"choice"}, loss_score={"score"})
        for name, factor in scale.items():
            gradients = torch.autograd.grad(output[name] * factor, tuple(probes.values()),
                                            retain_graph=True, allow_unused=True)
            observed = {key for key, grad in zip(probes, gradients, strict=True) if grad is not None}
            c.require(observed == expected.get(name, {"flow"}), f"Unexpected output gradient path: {name} {observed}")
            observed_norms[name] = {key: torch.linalg.vector_norm(grad.float())
                                    for key, grad in zip(probes, gradients, strict=True) if grad is not None}
            disconnected[name] = sorted(set(probes) - observed)
        values = torch.stack([value for row in observed_norms.values() for value in row.values()]).tolist()
        c.require(all(map(math.isfinite, values)), "Nonfinite supervised output gradient")
        values = iter(values)
        norms = {name: {key: next(values) for key in row} for name, row in observed_norms.items()}
        mse = norms["loss_mse"]["flow"]
        ratio = norms["loss_endpoint"]["flow"] / mse if mse else None
        if ratio is None or ratio > 1:
            print(f"XR1_JOINT_WARNING endpoint_to_flow_ratio={ratio} weighted_flow_norm={mse}", flush=True)
        print("XR1_JOINT_PER_LOSS_GRADIENT " + json.dumps(dict(
            step=int(self.global_step), scope="forward_output_flow_velocity_choice_score",
            gradient_norms=norms, expected_disconnected=disconnected,
            maximum_endpoint_to_weighted_mse_norm_ratio=ratio)), flush=True)

    def on_before_optimizer_step(self, optimizer):
        # Every selected module reaches at least one of the supervised heads
        # on a packed two-view batch. A connected all-zero gradient is valid.
        gradients = []
        for name, param in self.selected_parameters:
            grad = param.grad
            c.require(grad is not None, f"Missing required supervised gradient: {name}")
            c.require(grad.shape == param.shape and grad.dtype == torch.float32,
                      f"Incompatible selected gradient: {name}")
            gradients.append(grad.detach())
        norms = torch.stack(torch._foreach_norm(gradients, 2))
        c.require(bool(torch.isfinite(norms).all()), "Nonfinite selected gradient or gradient norm")
        if int(self.global_step) in DIAGNOSTIC_STEPS:
            self.startup_gradient_norms = norms

    def on_save_checkpoint(self, checkpoint):
        step = int(self.global_step)
        c.require(1 <= step <= c.STEPS and checkpoint["global_step"] == step, "Invalid completed checkpoint step")
        checkpoint[META_KEY] = self.checkpoint_binding
        checkpoint["xr1_motion_replay_contract"] = self._replay_contract
        checkpoint["xr1_motion_replay"] = checkpoint_cursor(self._replay_contract, step)
        checkpoint[ORDER_KEY] = [list(entry) for entry in self.optimizer_order.items()]
        checkpoint[RNG_KEY] = rng_state()
        checkpoint[TENSOR_HASHES] = tensor_checksums(checkpoint["state_dict"])
        validate_checkpoint(checkpoint, self.checkpoint_binding, self.policy_report,
                            names_by_group=self.optimizer_order, optimizer_spec=self._spec["optimizer_contract"],
                            check_values=False,
                            cuda_rng_devices=int(self.trainer.strategy.root_device.type == "cuda"))

    def on_load_checkpoint(self, checkpoint):
        raise RuntimeError("Joint expanded full-state resume is unqualified")
