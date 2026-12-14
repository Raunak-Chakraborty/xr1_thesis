"""Losses for the explicitly selected TCP expanded experiment."""
import torch
from torch import nn
from torch.nn import functional as F

from mibot.utils.doosan_motion_loss import masked_weighted_mean
from mibot.utils.io import ACTION_EPS

HORIZONS = (3, 5, 8)
TRANSLATION_FLOOR_M = 1e-6
ROTATION_FLOOR_RAD = 1e-6


def trajectory_coefficient(step, maximum=0.1):
    return maximum * min(1.0, max(0.0, (step - 500) / 1500))


def valid_values(value, mask, label):
    value = torch.where(mask, value, 0)
    if not torch.isfinite(value).all():
        raise FloatingPointError(f"Nonfinite supervised {label}")
    return value


def reconstruct_clean(noisy, timestep, velocity):
    if noisy.shape != velocity.shape or timestep.shape != (noisy.shape[0], 1, 1):
        raise ValueError("Flow expects matching [repeated batch, suffix, channels] and [repeated batch, 1, 1]")
    return noisy.float() + (1 - timestep.float()) * velocity.float()


def so3_exp(rotvec):
    """Rodrigues with polynomial branches at zero and a safe sqrt branch."""
    x, y, z = rotvec.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1)
    skew = skew.reshape(*rotvec.shape[:-1], 3, 3)
    angle2 = rotvec.square().sum(-1)
    small = angle2 < 1e-4
    angle = torch.where(small, 1.0, angle2).sqrt()
    a = torch.where(small, 1 - angle2 / 6 + angle2.square() / 120, angle.sin() / angle)
    # Half-angle formulation avoids cancellation in 1 - cos(theta).
    b = torch.where(small, 0.5 - angle2 / 24 + angle2.square() / 720,
                    0.5 * (torch.sin(angle / 2) / (angle / 2)).square())
    eye = torch.eye(3, dtype=rotvec.dtype, device=rotvec.device)
    return eye + a[..., None, None] * skew + b[..., None, None] * (skew @ skew)


def masked_mean(value, mask):
    return torch.where(mask, value, 0).sum() / mask.sum().clamp_min(1)


def endpoint_eligibility(valid):
    return {h: (valid[:, :h, :3].all(1), valid[:, :h, 3:6].all(dim=(1, 2))) for h in HORIZONS}


def endpoint_counts(eligibility):
    counts = {}
    for horizon, (translation, rotation) in eligibility.items():
        counts[f"trajectory_h{horizon}_translation_axes"] = translation.sum()
        counts[f"trajectory_h{horizon}_rotation_windows"] = rotation.sum()
    return counts


def trajectory_losses(noisy, timestep, velocity, target, mask, mean, std, prefix):
    if not 0 <= prefix <= 6 or noisy.shape[1:] != (30 - prefix, 60):
        raise ValueError("Unexpected action suffix")
    if target.shape != noisy.shape or mask.shape != noisy.shape:
        raise ValueError("Unexpected trajectory target/mask shape")
    with torch.autocast(device_type=noisy.device.type, enabled=False):
        valid = mask[..., :6].bool()
        # Training already checks supervised clean actions and flow values.
        # Mask before converting to physical units and check the returned losses.
        noisy = torch.where(valid, noisy[..., :6].float(), 0)
        velocity = torch.where(valid, velocity[..., :6].float(), 0)
        target = torch.where(valid, target[..., :6].float(), 0)
        clean = reconstruct_clean(noisy, timestep, velocity)
        mu = mean[prefix:prefix + max(HORIZONS), :6].float()
        scale = std[prefix:prefix + max(HORIZONS), :6].float() + ACTION_EPS
        limit = len(mu)
        eligible_rows = valid[:, :limit]
        prediction = torch.where(eligible_rows, clean[:, :limit] * scale + mu, 0)
        truth = torch.where(eligible_rows, target[:, :limit] * scale + mu, 0)
        pred_rot = so3_exp(prediction[..., 3:6])
        true_rot = so3_exp(truth[..., 3:6])
        pred_cumulative = true_cumulative = torch.eye(3, device=noisy.device, dtype=torch.float32)
        eligibility = endpoint_eligibility(eligible_rows)
        translations, rotations = [], []
        for row in range(limit):
            pred_cumulative = pred_rot[:, row] @ pred_cumulative
            true_cumulative = true_rot[:, row] @ true_cumulative
            horizon = row + 1
            if horizon not in eligibility:
                continue
            translation_ok, rotation_ok = eligibility[horizon]
            translation_scale = scale[:horizon, :3].square().sum(0).sqrt().clamp_min(TRANSLATION_FLOOR_M)
            rotation_scale = scale[:horizon, 3:6].square().sum().sqrt().clamp_min(ROTATION_FLOOR_RAD)
            delta = (prediction[:, :horizon, :3] - truth[:, :horizon, :3]).sum(1)
            translations.append(masked_mean(F.smooth_l1_loss(delta / translation_scale,
                                                              torch.zeros_like(delta), reduction="none"),
                                             translation_ok))
            # ||R-P||_F / sqrt(2) = 2 sin(theta/2). Squared form is smooth at zero.
            chord2 = (pred_cumulative - true_cumulative).square().sum(dim=(-1, -2)) / 2
            # Pseudo-Huber, rationalized for stable small-error values.
            scaled2 = chord2 / rotation_scale.square()
            rotations.append(masked_mean(scaled2 / (torch.sqrt(1 + scaled2) + 1), rotation_ok))
        translation = torch.stack(translations).mean()
        rotation = torch.stack(rotations).mean()
        return translation, rotation, endpoint_counts(eligibility)


def masked_flow_loss(pred, target, mask, weight, focus, excluded_dims):
    """Preserve supervised MSE weighting and FFT only complete motion channels."""
    mask = mask.bool()
    with torch.autocast(device_type=pred.device.type, enabled=False):
        pred = valid_values(pred.float(), mask, "flow prediction")
        target = valid_values(target.float(), mask, "flow target")
        if weight is None:
            weight = mask.to(torch.float32)
        else:
            # The async suffix weight is used only by the optional prefix path.
            with torch.no_grad():
                weight = valid_values(weight.float(), mask, "flow weight")
                denom = masked_mean(weight, mask)
                supervised = mask.any()
                if supervised and denom <= 0:
                    raise FloatingPointError("Historical prefix weights have zero supervised mean")
                weight = torch.where(mask, (weight / torch.where(supervised, denom, 1)).clamp(0.5, 5), 0)
        mse = masked_weighted_mean((pred - target).square() * weight, mask, focus)
        complete = mask[..., :6].all(dim=1)
        for channel in excluded_dims:
            if 0 <= channel < 6:
                complete[:, channel] = False
        delta = torch.where(complete[:, None, :], pred[..., :6] - target[..., :6], 0)
        spectrum = torch.fft.rfft(delta, dim=1).abs()
        supervised_weight = weight[..., :6].mean(1)
        frequency = masked_mean(spectrum * supervised_weight[:, None, :],
                                complete[:, None, :].expand_as(spectrum))
        return mse, frequency, complete.sum()


class ExpandedObjective(nn.Module):
    def __init__(self, mean, std, *, maximum=0.1):
        super().__init__()
        mean, std = (torch.as_tensor(value, dtype=torch.float32) for value in (mean, std))
        if (mean.shape != (30, 60) or std.shape != mean.shape or not torch.isfinite(mean).all()
                or not torch.isfinite(std).all() or (std < 0).any()):
            raise ValueError("Invalid frozen action normalization")
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("std", std, persistent=False)
        self.maximum = maximum
        self.step = 0
        self.diagnostic = False
        self.observe_eligibility = False

    def forward(self, noisy, timestep, pred, action, mask, prefix):
        coefficient = trajectory_coefficient(self.step, self.maximum)
        if not coefficient and not self.diagnostic:
            if self.observe_eligibility:
                return endpoint_counts(endpoint_eligibility(mask[..., :6].bool()))
            return {}
        translation, rotation, counts = trajectory_losses(
            noisy, timestep, pred, action, mask, self.mean, self.std, prefix)
        trajectory = (translation + rotation) / 2
        return dict(loss_trajectory=trajectory, loss_trajectory_translation=translation,
                    loss_trajectory_rotation=rotation, trajectory_weight=trajectory.new_tensor(coefficient),
                    **counts)
