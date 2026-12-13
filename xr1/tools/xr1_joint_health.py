"""Joint training health and true full-state checkpoint receipts."""
from __future__ import annotations

import json
import random
from collections import Counter

from mibot.utils.doosan_action_contract import JOINT, file_sha, write_json
from mibot.utils.doosan_checkpoint_dispatch import RECEIPT_SCHEMA, validate_joint_checkpoint
from tools.xr1_alignment_health import AlignmentHealth


def proposed_prefix_histogram(steps, rank=0):
    counts = Counter()
    for step in range(steps):
        rng = random.Random(900100 + 997 * step + rank)
        counts[rng.randint(1, 6) if rng.random() < 0.5 else 0] += 1
    return counts


def joint_health(root):
    import torch

    alignment = type(AlignmentHealth.build(root))

    class JointHealth(alignment):
        def __init__(self):
            super().__init__()
            self.startup_accepted = False
            self.first_update_verified = False
            self.valid_values = 0
            self.total_values = 0
            self.frequency = [0.0, 0.0, 0.0]

        def on_train_start(self, trainer, pl_module):
            super().on_train_start(trainer, pl_module)
            model = pl_module.model
            params = list(pl_module.parameters())
            if (model.num_steps != 5 or model.training_repeat != 4
                    or any(p.dtype != torch.bfloat16 for p in params if not p.requires_grad)
                    or model.action_contract != pl_module.joint_identity["action_contract"]):
                raise RuntimeError("Joint architecture, dtype or semantic identity drift")
            write_json(root / "startup_identity.json", pl_module.joint_identity)

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            # Baseline callback RNG is followed by the inherited runner RNG.
            super().on_train_batch_start(trainer, pl_module, batch, batch_idx)
            mask = batch["action_mask"]
            if mask.shape != (24, 30, 60) or not mask[:, 0, :6].all():
                raise RuntimeError("Joint coverage or batch contract failed")
            self.valid_values += int(mask[:, :, :7].sum())
            self.total_values += 24 * 30 * 7

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            had_witness = self.first is not None
            super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
            step = int(trainer.global_step)
            if step == 1:
                self.first_update_verified = had_witness and self.first is None
            losses = {name: float(outputs[name].detach()) for name in ("loss_mse", "loss_freq", "loss_l1", "loss_score")}
            for i, key in enumerate(("freq_eligible_channels", "freq_candidate_channels", "freq_contribution")):
                self.frequency[i] += float(outputs[key])
            if step <= 64 or step % 2000 == 0:
                print("JOINT_HEALTH=" + json.dumps(dict(
                    step=step, losses=losses, active_valid_values=self.valid_values,
                    active_possible_values=self.total_values, effective_prefix_counts=dict(self.counts),
                    frequency_eligible=self.frequency[0], frequency_denominator=self.frequency[1],
                    mean_frequency_contribution=self.frequency[2] / step,
                    gpu_peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                ), allow_nan=False, sort_keys=True), flush=True)
            if step == 64:
                if self.proposed != proposed_prefix_histogram(64) or not self.first_update_verified:
                    raise RuntimeError("First-64 RNG or first-update witness mismatch")
                if not 0 < self.frequency[0] <= self.frequency[1]:
                    raise RuntimeError("First-64 frequency coverage mismatch")
                write_json(root / "first64.json", {
                    "schema": "xr1_joint_first64_v1", "status": "PASS", "updates": 64,
                    "first_update_verified": self.first_update_verified,
                    "identity": pl_module.joint_identity, "effective_prefix": dict(self.counts),
                    "proposed_prefix": dict(self.proposed), "active_valid_values": self.valid_values,
                    "active_possible_values": self.total_values, "frequency_eligible": self.frequency[0],
                    "frequency_denominator": self.frequency[1], "frequency_fraction": self.frequency[0] / self.frequency[1],
                    "frequency_contribution_mean": self.frequency[2] / 64,
                    "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                })
                self.startup_accepted = True

        def on_save_checkpoint(self, trainer, pl_module, checkpoint):
            checkpoint["joint_health"] = {
                "effective_prefix": dict(self.counts), "proposed_prefix": dict(self.proposed),
                "callback_seed_base": 202612060000, "runner_seed_base": 900100,
                "runner_step_stride": 997, "first64_accepted": self.startup_accepted,
                "valid_values": self.valid_values, "total_values": self.total_values,
                "frequency_eligible": self.frequency[0], "frequency_denominator": self.frequency[1],
            }

    return JointHealth()


def checkpoint_receipt(path, runner, expected_step):
    import torch

    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    parameters = {n: p for n, p in runner.named_parameters() if p.requires_grad}
    step = validate_joint_checkpoint(
        checkpoint, runner.joint_identity, parameters=parameters, optimizer_spec=runner._optimizer_spec,
        replay_contract=runner._replay_contract,
    )
    if step != expected_step or (step >= 64 and not checkpoint["joint_health"]["first64_accepted"]):
        raise ValueError("Checkpoint does not match expected step or health state")
    receipt = {
        "schema": RECEIPT_SCHEMA, "representation": JOINT, "action_contract": runner.action_contract,
        "identity": runner.joint_identity, "checkpoint_sha256": file_sha(path), "global_step": step,
    }
    output = path.with_suffix(".dispatch.json")
    write_json(output, receipt)
    print(f"JOINT_CHECKPOINT_VERIFIED step={step} sha256={receipt['checkpoint_sha256']}", flush=True)
    return receipt
