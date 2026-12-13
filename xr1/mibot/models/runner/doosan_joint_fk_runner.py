"""Fresh optimizer continuation with strict parent-master initialization."""
import math
import os
import random

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR

from mibot.models import MIMODEL
from mibot.models.VLA.XR1_joint_fk import xr1_joint_fk_from12k
from mibot.models.runner.base_runner import BaseRunner
from mibot.models.runner.doosan_compact_runner import DoosanCompactRunner
from mibot.utils.cosine_warmup import cosine_factor
from mibot.utils import joint_fk_checkpoint as ck, joint_fk_contract as c
from mibot.utils.claix_checkpoint import rng_state
from mibot.utils.joint_expanded_checkpoint import TENSOR_HASHES, tensor_checksums
from mibot.utils.joint_expanded_loss import JointEndpointObjective
from mibot.utils.joint_fk_loss import CartesianObjective, eligible_rows, output_gradient_norm
from mibot.utils.tcp_expanded_checkpoint import install_partial_state
from mibot.utils.tcp_expanded_policy import (
    apply_policy, build_optimizer, inventories, ordered_optimizer_contract, promote_selected,
)

require = c.parent.require


def seed_update(step):
    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    require(rank == 0 and 0 <= step < c.STEPS, "Invalid local update or model RNG rank")
    seed = c.SETTINGS["model_seed"] + 997 * step + rank
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed % 2**32)


def diagnostics_due(step):
    return step + 1 in (1, 16, 64, c.RAMP) or (step + 1) % c.SAVE_EVERY == 0


@MIMODEL.register_module()
class DoosanJointFKRunner(DoosanCompactRunner):
    def __init__(self, params):
        super().__init__(params)
        self.spec = params["joint_fk"]
        self.recipe = self.spec["recipe"]
        self.policy_report = self.spec["inventory"]
        self.optimizer_spec = self.spec.get("optimizer_contract")
        self.last_diagnostics = {}
        self.gradient_audit = None
        self.live_optimizer = None
        require(self._pretrained == str(c.parent.BASE) and self._resume_step == 0, "Invalid warm-start configuration")

    def configure_model(self):
        if hasattr(self, "model"):
            return
        BaseRunner.configure_model(self)
        require(isinstance(self.model, xr1_joint_fk_from12k) and
                (self.model.training_repeat, self.model.num_steps, self.model.action_shape, self.model.async_train)
                == (4, 5, (30, 60), False), "Continuation architecture drift")
        selected = apply_policy(self.model, c.parent.PRIMARY)
        require(inventories(self.model)[c.parent.PRIMARY] == self.policy_report, "Live selected inventory differs")
        promote_selected(self.model, selected)
        install_partial_state(self, self.policy_report["rows"])
        self.initialize_selected()
        self.model.endpoint_objective = JointEndpointObjective(self.spec["mean"], self.spec["std"], maximum=.1)
        self.set_cartesian(self.recipe["objective"]["fk_maximum"])

    def initialize_selected(self):
        path = self.spec["parent_checkpoint"]
        snapshot = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        require(snapshot["global_step"] == c.PARENT_STEP, "Wrong parent step")
        expected = self.spec["parent_tensor_sha256"]
        require(snapshot[TENSOR_HASHES] == expected and tensor_checksums(snapshot["state_dict"]) == expected,
                "Wrong warm-start tensor bytes")
        self.load_state_dict(snapshot["state_dict"])
        actual = tensor_checksums(self.state_dict())
        require(actual == expected, "Exact FP32 warm-start equality failed")
        self.initialization = dict(checkpoint_sha256=c.PARENT_SHA, parent_step=c.PARENT_STEP,
                                   tensor_sha256=actual, local_step=0, optimizer_state_inherited=False)

    def set_cartesian(self, maximum):
        self.model.cartesian_objective = (CartesianObjective(self.spec["chain"], self.spec["mean"], self.spec["std"],
                                                             self.spec["scales"], maximum) if maximum else None)

    def configure_optimizers(self):
        optimizer = build_optimizer(self.named_parameters(), c.parent.PRIMARY, self.policy_report,
                                    muon_lr=c.MUON_LR, adamw_lr=c.ADAMW_LR)
        actual = ordered_optimizer_contract(optimizer, self.named_parameters())
        require(not optimizer.state, "Continuation optimizer must start empty")
        if self.optimizer_spec is None:
            self.optimizer_spec = actual  # Independent CPU qualification records the real backend.
        require(actual == self.optimizer_spec, "Optimizer routing/backend changed")
        self.selected_parameters = tuple((n, p) for n, p in self.model.named_parameters() if p.requires_grad)
        self.live_optimizer = optimizer
        self.checkpoint_binding = ck.binding(self.recipe, self.policy_report, self.spec["config_sha256"],
                                             self.spec["parent_recipe"], self.optimizer_spec)
        scheduler = LambdaLR(optimizer, lambda step: cosine_factor(step, c.WARMUP, c.STEPS))
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    def training_step(self, batch, batch_idx):
        step = int(self.global_step)
        seed_update(step)
        rows = self.spec["draws"][step*c.BATCH:(step+1)*c.BATCH]
        identities = batch["fk_sample_identity"].detach().cpu().numpy()
        probe_slot = getattr(self, "_cpu_qualification_probe_slot", None)
        if probe_slot is not None:
            from mibot.utils.joint_fk_cpu_reference import cpu_probe_rows
            rows = cpu_probe_rows(rows, probe_slot, step=step, device=self.device.type,
                                  cuda_visible=os.getenv("CUDA_VISIBLE_DEVICES"), cuda_available=torch.cuda.is_available())
        require(np.array_equal(identities, rows[:, :4]), "Live batch identity differs from parent draw segment")
        objective = self.model.endpoint_objective
        objective.step = c.PARENT_STEP + step
        objective.diagnostic = diagnostics_due(step)
        self.model.cartesian_step = step
        output = self.model(batch, return_loss=True)
        require(all(torch.isfinite(output[name]).item() for name in output if name.startswith("loss")),
                "Nonfinite optimized or component loss")
        active = self.model.cartesian_objective is not None
        self.last_diagnostics = {}
        if objective.diagnostic:
            self.last_diagnostics = self.loss_diagnostics(output)
            self.last_diagnostics.update(
                cursor=c.cursor(step + 1), draws=rows.tolist(), fk_enabled=active,
                routes=np.bincount(rows[:, 4], minlength=4).tolist(),
                eligible=eligible_rows(batch["action_mask"]).sum(0).tolist(),
                applied_lrs={g["group_name"]: g["lr"] for g in self.live_optimizer.param_groups})
        self.model.loss_probes = None
        result = {name: value if name == "loss" else value.detach() for name, value in output.items()}
        result["fk_enabled"] = result["loss"].new_tensor(float(active))
        metrics = {f"train/{name}": value.detach().float() for name, value in result.items()}
        self.log_dict(metrics, on_step=True, on_epoch=False, batch_size=len(rows))
        return result

    def loss_diagnostics(self, output):
        probes = self.model.loss_probes
        factors = {"loss_mse": .5, "loss_freq": 1., "loss_l1": .5, "loss_score": .5, "loss_endpoint": .1}
        norms = {}
        for term, weight in factors.items():
            probe = {"loss_l1": "choice", "loss_score": "score"}.get(term, "flow")
            norms[term] = output_gradient_norm(output[term] * weight, probes[probe])
        terms = {term: dict(raw=float(output[term].detach()), coefficient=weight,
                            contribution=float(output[term].detach()) * weight)
                 for term, weight in factors.items()}
        if "loss_fk" in output:
            for term in ("loss_fk", "loss_fk_position", "loss_fk_orientation"):
                vector = torch.autograd.grad(output[term], tuple(probes.values()), retain_graph=True, allow_unused=True)
                require(vector[0] is not None and vector[1:] == (None, None), "Unexpected FK gradient path")
                norms[term] = float(torch.linalg.vector_norm(vector[0].float()))
            denom = norms["loss_mse"]
            require(denom > 1e-12 or norms["loss_fk"] == 0, "Near-zero flow gradient denominator")
            weight = float(output["fk_weight"])
            ratio = norms["loss_fk"] / denom if denom > 1e-12 else 0.
            projected = ratio * self.model.cartesian_objective.maximum
            require(math.isfinite(projected), "Nonfinite projected FK gradient ratio")
            terms["loss_fk"] = dict(raw=float(output["loss_fk"].detach()), coefficient=weight,
                                    contribution=weight * float(output["loss_fk"].detach()))
            self.last_diagnostics = dict(actual_gradient_ratio=ratio * weight, projected_gradient_ratio=projected,
                                         warning=projected > .20)
            # Save the guard audit before raising, for the failure export.
            self.last_diagnostics.update(output_gradient_norms=norms, terms=terms)
            if projected > .20:
                print(f"FK_PROJECTED_GRADIENT_RATIO_WARNING step={self.global_step + 1} ratio={projected:.8g}",
                      flush=True)
            require(projected <= .25, "Projected full-ramp FK gradient ratio exceeds .25")
        require(all(math.isfinite(x) for x in norms.values()), "Nonfinite component gradient norms")
        return self.last_diagnostics | dict(output_gradient_norms=norms, terms=terms)

    def on_before_optimizer_step(self, optimizer):
        grads = []
        for name, param in self.selected_parameters:
            grad = param.grad
            require(grad is not None and grad.dtype == torch.float32 and grad.shape == param.shape,
                    f"Missing or incompatible selected gradient: {name}")
            grads.append(grad.detach())
        norms = torch.stack(torch._foreach_norm(grads, 2))
        require(torch.isfinite(norms).all().item(), "Nonfinite selected gradient")
        if diagnostics_due(int(self.global_step)):
            self.gradient_audit = dict(zip((n for n, _ in self.selected_parameters), norms.tolist(), strict=True))

    def on_save_checkpoint(self, checkpoint):
        step = int(self.global_step)
        checkpoint.update({ck.META_KEY: self.checkpoint_binding, "joint_fk_cursor": c.cursor(step),
                           "joint_fk_optimizer_order": self.optimizer_spec["parameter_order"],
                           "joint_fk_rng": rng_state(), "joint_fk_tensor_sha256": tensor_checksums(checkpoint["state_dict"])})
        ck.validate_checkpoint(checkpoint, self.checkpoint_binding, self.policy_report,
                               optimizer_spec=self.optimizer_spec, check_values=False,
                               cuda_rng_devices=int(self.device.type == "cuda"))

    def on_load_checkpoint(self, checkpoint):
        raise RuntimeError("Continuation checkpoints are qualified for offline restore only")
