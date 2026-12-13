"""FP32 flow reconstruction and complete-series frequency loss from the TCP qualification."""

import torch

from mibot.utils.doosan_motion_loss import masked_weighted_mean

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


def masked_mean(value, mask):
    return torch.where(mask, value, 0).sum() / mask.sum().clamp_min(1)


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
