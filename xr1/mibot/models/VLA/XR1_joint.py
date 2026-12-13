"""Joint-only masked loss safeguards with inherited XR1 architecture."""
import torch
from torch.nn import functional as F

from mibot.models import MIMODEL
from mibot.models.VLA.XR1 import xr1
from mibot.utils.doosan_action_contract import validate_action_contract
from mibot.utils.doosan_motion_loss import masked_weighted_mean

MOTION = 6


def clean_targets(values, mask):
    if values.shape != mask.shape or not torch.all((mask == 0) | (mask == 1)):
        raise ValueError("Expected an aligned binary target mask")
    cleaned = torch.where(mask.bool(), values, 0)
    if not torch.isfinite(cleaned).all():
        raise ValueError("Nonfinite supervised joint target")
    return cleaned


def normalized_weights(weight, mask):
    with torch.no_grad():
        safe = torch.where(mask, weight, 0)
        denom = safe[mask].mean() if mask.any() else safe.new_zeros(())
        if not torch.isfinite(denom):
            raise RuntimeError("Nonfinite prefix error weight")
        if denom <= 0:
            return torch.ones_like(weight)
        return (safe / denom).clamp_(0.5, 5.0)


@MIMODEL.register_module()
class xr1_joint_relative(xr1):
    def __init__(self, *, action_contract, **params):
        self.action_contract = validate_action_contract(action_contract).to_dict()
        super().__init__(**params)
        if self.freq_excluded_dims != [6, 17, 18, 19] or self.freq_coefficient != 1.0:
            raise ValueError("Joint frequency configuration drift")

    def forward(self, batch, return_loss=False):
        if not self.training:
            return super().forward(batch, return_loss=return_loss)
        batch = batch.copy()
        action, mask = batch["action"], batch["action_mask"]
        if action.ndim != 3 or action.shape[1:] != (30, 60) or mask[..., 7:].any():
            raise ValueError("Invalid 30x60 joint training grid")
        action = clean_targets(action, mask)
        valid = mask.bool().any(dim=-1)
        lengths = batch["vlm_action_actual_length"]
        if lengths.shape != (len(action),) or not torch.equal(lengths, valid.sum(dim=1)) or (lengths == 0).any():
            raise ValueError("Joint choice lengths do not match supervised horizon rows")
        choice = clean_targets(batch["vlm_action_target"], batch["vlm_action_mask"])
        if not torch.equal(batch["vlm_action_mask"], mask[valid]) or not torch.equal(choice, action[valid]):
            raise ValueError("Joint choice targets do not match the retained horizon rows")
        batch["action"] = action
        batch["vlm_action_target"] = choice
        result = super().forward(batch, return_loss=return_loss)
        if return_loss:
            eligible, count = self._frequency_coverage
            result.update(
                freq_eligible_channels=eligible,
                freq_candidate_channels=count,
                freq_coverage=eligible / count.clamp_min(1),
                freq_contribution=result["loss_freq"].detach() * self.freq_coefficient,
                effective_prefix=eligible.new_tensor(float(self._alignment_effective_prefix)),
            )
        return result

    def compute_flow_loss(self, pred, target, action_mask, weight, motion_focus=None):
        mask = action_mask.bool()
        pred, target, weight = pred.float(), target.float(), weight.float()
        safe_pred = torch.where(mask, pred, 0)
        safe_target = torch.where(mask, target, 0)
        mse_weight = normalized_weights(weight, mask)
        loss_mse = masked_weighted_mean(
            F.mse_loss(safe_pred, safe_target, reduction="none") * mse_weight, mask, motion_focus,
        )
        motion_mask = mask[..., :MOTION]
        eligible = motion_mask.all(dim=1)
        if mask.shape[1] == 0:
            eligible = torch.zeros_like(eligible)
        self._frequency_coverage = (
            eligible.sum().detach().float(), pred.new_tensor(float(eligible.numel())),
        )
        if not eligible.any():
            return loss_mse, safe_pred.sum() * 0.0
        # Gather real, complete time series before applying FFT.
        pred_series = pred[..., :MOTION].transpose(1, 2)[eligible]
        target_series = target[..., :MOTION].transpose(1, 2)[eligible]
        raw_weight = weight[..., :MOTION].transpose(1, 2)[eligible]
        freq_weight = normalized_weights(raw_weight, torch.ones_like(raw_weight, dtype=torch.bool)).mean(dim=-1)
        freq = (torch.fft.rfft(pred_series) - torch.fft.rfft(target_series)).abs()
        return loss_mse, (freq * freq_weight[:, None]).mean()


@MIMODEL.register_module()
class xr1_joint_expanded(xr1_joint_relative):
    def __init__(self, *, action_contract, **params):
        from mibot.utils.joint_expanded_contract import validate_action

        self.action_contract = validate_action(action_contract)
        # Reuse the joint input validation and forward path with the v2 contract.
        xr1.__init__(self, **params)
        if self.async_train or self.freq_coefficient != 1.0 or self.freq_excluded_dims != [6, 17, 18, 19]:
            raise ValueError("Unexpected joint expanded async or frequency configuration")
        self.endpoint_objective = None
        self.loss_probes = None

    def compute_flow_loss(self, pred, target, action_mask, weight, motion_focus=None):
        from mibot.utils.expanded_flow import masked_flow_loss

        mse, frequency, complete = masked_flow_loss(
            pred, target, action_mask, None, motion_focus, self.freq_excluded_dims,
        )
        self._frequency_coverage = complete.detach().float(), pred.new_tensor(
            pred.shape[0] * MOTION, dtype=torch.float32,
        )
        return mse, frequency

    def compute_choice_loss(self, action_pred, score_pred, target, mask, actual_lengths):
        from mibot.utils.joint_expanded_loss import safe_choice_inputs

        choices, score, target = safe_choice_inputs(action_pred, score_pred, target, mask, self.n_choices)
        return super().compute_choice_loss(choices, score, target, mask, actual_lengths)

    def additional_training_loss(self, noisy, timestep, pred, action, mask, prefix, choice, score):
        objective = self.endpoint_objective
        if objective is None:
            raise RuntimeError("Missing qualified endpoint normalization")
        if objective.diagnostic:
            self.loss_probes = {"flow": pred, "choice": choice, "score": score}
        return objective(noisy, timestep, pred, action, mask, prefix)
