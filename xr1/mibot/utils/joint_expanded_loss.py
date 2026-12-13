"""Training-only endpoint loss on observation-relative joint displacements."""
import torch
from torch import nn
from torch.nn import functional as F

from mibot.utils.doosan_action_contract import ACTION_EPS
from mibot.utils.expanded_flow import reconstruct_clean, trajectory_coefficient, valid_values

HORIZONS = (3, 5, 8)
ROW_SCALE_FLOOR_RAD = 1e-6


def endpoint_loss(noisy, timestep, pred, action, mask, mean, std):
    if (pred.ndim != 3 or pred.shape[1:] != (30, 60) or pred.shape != noisy.shape
            or pred.shape != action.shape or mask.shape != pred.shape):
        raise ValueError("Expected repeated full-horizon joint flow tensors")
    rows = [h - 1 for h in HORIZONS]
    valid = mask[:, rows, :6].bool()
    with torch.autocast(device_type=pred.device.type, enabled=False):
        velocity = valid_values(pred[:, rows, :6].float(), valid, "endpoint velocity")
        xt = valid_values(noisy[:, rows, :6].float(), valid, "endpoint noisy action")
        truth = valid_values(action[:, rows, :6].float(), valid, "endpoint target")
        clean = reconstruct_clean(xt, timestep, velocity)
        scale = std[rows, :6].float() + ACTION_EPS
        center = mean[rows, :6].float()
        error_rad = (clean * scale + center) - (truth * scale + center)
        error = torch.where(valid, error_rad / scale.clamp_min(ROW_SCALE_FLOOR_RAD), 0)
        values = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none")
        counts = valid.sum(dim=0)
        cell_mean = values.sum(dim=0) / counts.clamp_min(1)
        return cell_mean.sum() / (counts > 0).sum().clamp_min(1), counts


class JointEndpointObjective(nn.Module):
    def __init__(self, mean, std, *, maximum=0.1):
        super().__init__()
        from mibot.utils.doosan_joint_action import validate_action_stats

        mean, std = validate_action_stats(mean, std)
        self.register_buffer("mean", torch.tensor(mean), persistent=False)
        self.register_buffer("std", torch.tensor(std), persistent=False)
        if not 0 <= maximum <= 0.1:
            raise ValueError("Invalid joint endpoint coefficient")
        self.maximum = maximum
        self.step = 0
        self.diagnostic = False

    def forward(self, noisy, timestep, pred, action, mask, prefix):
        if prefix:
            raise ValueError("Joint endpoint supervision requires the original observation origin")
        coefficient = trajectory_coefficient(self.step, self.maximum)
        result = {}
        if coefficient or self.diagnostic:
            loss, counts = endpoint_loss(noisy, timestep, pred, action, mask, self.mean, self.std)
            for horizon, count in zip(HORIZONS, counts.sum(dim=1), strict=True):
                result[f"endpoint_h{horizon}_channels"] = count
            result.update(loss_endpoint=loss, endpoint_weight=loss.new_tensor(coefficient))
        return result


def safe_choice_inputs(prediction, score, target, mask, n_choices):
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        choices = prediction.float().reshape(len(target), n_choices, target.shape[-1])
        choices = valid_values(choices, mask[:, None].bool(), "choice prediction")
        target = valid_values(target.float(), mask.bool(), "choice target")
        score = valid_values(score.float(), torch.ones_like(score, dtype=torch.bool), "score prediction")
    return choices, score, target
