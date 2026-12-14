"""Fresh Last1 optimizer over exact FP32 Muon48 parent masters."""
import os
import random

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR

from mibot.models.runner.base_runner import BaseRunner
from mibot.models.runner.doosan_fresh_runner import cosine_factor
from mibot.utils import tcp_continuation_contract as c
from mibot.utils.doosan_fresh_optimizer import create_motion_optimizer
from mibot.utils.tcp_continuation_checkpoint import binding, restore_masters, tensor_hash, verify_policy
from mibot.utils.tcp_continuation_loss import Objective
from mibot.utils.tcp_continuation_replay import AUX
from mibot.utils.tcp_expanded_policy import apply_policy, inventories, optimizer_contract, promote_selected

p = c.parent


def fresh_optimizer(named, report):
    optimizer, routing = create_motion_optimizer(named, last_n=1, kind="hybrid_muon",
                                                 adamw_lr=c.ADAMW_LR, muon_lr=c.MUON_LR)
    p.require(routing["sha256"] == report["routing_sha256"] and not optimizer.state,
              "Fresh optimizer routing or empty state mismatch")
    return optimizer


class DoosanTCPContinuationRunner(BaseRunner):
    def __init__(self, params, report):
        super().__init__(params)
        self.report = report
        verify_policy(report)
        self.recipe = self.objective = None

    def configure_model(self):
        if hasattr(self, "model"):
            return
        super().configure_model()
        p.require((self.model.training_repeat, self.model.num_steps, self.model.action_shape,
                   self.model.state_shape, self.model.async_train, self.model.attn_implementation)
                  == (4, 5, (30, 60), (1, 60), False, "sdpa"), "TCP architecture drift")
        selected = apply_policy(self.model, c.POLICY)
        p.require(inventories(self.model)[c.POLICY] == self.report, "Live Last1 policy changed")
        promote_selected(self.model, selected)
        named = dict(self.named_parameters())
        parent_checkpoint = torch.load(c.PARENT_CHECKPOINT, map_location="cpu", mmap=True, weights_only=False)
        self.parent_masters = restore_masters(named, parent_checkpoint["state_dict"], self.report["rows"])
        del parent_checkpoint
        self.frozen_snapshot(check_release=True)

    def frozen_snapshot(self, *, check_release=False):
        if check_release:
            release = torch.load(self._pretrained, map_location="cpu", mmap=True, weights_only=True)["module"]
        snapshot = {}
        for name, param in self.named_parameters():
            if param.requires_grad:
                continue
            p.require(param.dtype == torch.bfloat16 and param.grad is None, f"Frozen parameter drift: {name}")
            if check_release:
                expected = release[name]
                p.require(expected.shape == param.shape and
                          tensor_hash(expected.to(torch.bfloat16)) == tensor_hash(param), f"Frozen release drift: {name}")
            snapshot[name] = param._version
        return snapshot

    def arm(self, recipe, mean, std):
        self.recipe = recipe
        self.objective = Objective(mean, std, recipe["scales"], recipe["run_id"],
                                   recipe["calibration"]["value"], recipe["frequency"])

    def configure_optimizers(self):
        named = dict(self.named_parameters())
        optimizer = fresh_optimizer(list(named.items()), self.report)
        p.require(optimizer_contract(optimizer) == self.recipe["optimizer_contract"], "Live optimizer defaults changed")
        choices = {id(param): name for name, param in named.items() if param.requires_grad}
        self.optimizer_order = [[group["group_name"], [choices[id(param)] for param in group["params"]]]
                                for group in optimizer.param_groups]
        scheduler = LambdaLR(optimizer, lr_lambda=lambda step: cosine_factor(step, c.WARMUP, c.STEPS, c.FLOOR))
        return dict(optimizer=optimizer, lr_scheduler=dict(scheduler=scheduler, interval="step"))

    def step_outputs(self, batch, step, objective=None):
        p.require(1 <= step <= c.STEPS and int(os.environ.get("RANK", "0")) == 0, "Invalid single-rank local step")
        seed = c.STEP_SEED + 997 * (step - 1)
        torch.random.default_generator.manual_seed(seed)
        if batch["action"].device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        random.seed(seed)
        np.random.seed(seed % 2**32)
        model_inputs = dict(batch)
        fields = model_inputs.pop(AUX)
        p.require(fields.dtype == torch.float32 and fields.shape == (len(batch["action"]), 7),
                  "Missing isolated FP32 training metadata")
        objective = self.objective if objective is None else objective
        return self.model(model_inputs, return_loss=True,
                          tcp_continuation=(objective, model_inputs["action"], fields, step))

    def training_step(self, batch, batch_idx):
        p.require(len(batch["action"]) == c.BATCH, "GPU training needs real batch24")
        return self.step_outputs(batch, int(self.global_step) + 1)["loss"]

    def audit_gradients(self):
        names, grads = [], []
        for name, param in self.named_parameters():
            if param.requires_grad:
                p.require(param.grad is not None and param.grad.dtype == torch.float32,
                          f"Missing or non-FP32 Last1 gradient: {name}")
                names.append(name)
                grads.append(param.grad)
        norms = torch.stack(torch._foreach_norm(grads, 2)).detach().cpu().tolist()
        p.require(len(norms) == 45 and np.isfinite(norms).all() and max(norms) > 0, "Invalid Last1 gradients")
        return dict(zip(names, norms, strict=True))

    def on_before_optimizer_step(self, optimizer):
        self.gradient_audit = self.audit_gradients()

    def checkpoint(self, step, optimizer, scheduler, *, cpu_probe=False):
        return {c.META: binding(self.recipe, self.report),
                "state_dict": {name: param.detach() for name, param in self.named_parameters() if param.requires_grad},
                "global_step": step, "cursor": dict(parent_step=c.PARENT_STEP, local_step=step,
                                                   exposure_step=c.PARENT_STEP + step, draws=step * c.BATCH),
                "calibration": self.objective.calibration.receipt(), "optimizer": optimizer.state_dict(),
                "optimizer_order": self.optimizer_order, "scheduler": scheduler.state_dict(),
                "qualification": "cpu_probe" if cpu_probe else "production"}

    def on_load_checkpoint(self, checkpoint):
        raise RuntimeError("TCP continuation accepts no training resume; use audited offline restore")
