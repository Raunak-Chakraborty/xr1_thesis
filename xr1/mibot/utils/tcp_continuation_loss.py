"""FP32 TCP objectives at the existing, repeated flow output."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from mibot.utils import tcp_continuation_contract as c
from mibot.utils.doosan_motion_loss import masked_weighted_mean
from mibot.utils.io import ACTION_EPS
from mibot.utils.tcp_expanded_loss import masked_mean, reconstruct_clean, so3_exp, valid_values

WAYPOINTS = frozenset(range(1, 9))


def historical_frequency(pred, target, mask, excluded_dims):
    """Synchronous historical FFT, using its original frequency-bin selection."""
    bins = mask[:, :mask.shape[1] // 2 + 1].clone()
    bins &= mask[:, -1].any(-1)[:, None, None]
    bins[..., excluded_dims] = False
    freq = (torch.fft.rfft(pred, dim=1) - torch.fft.rfft(target.float(), dim=1)).abs()
    return masked_mean(freq, bins)


def historical_flow_safe(pred, target, mask, focus, excluded_dims):
    """Original weighting with zero invalid temporal residuals."""
    pred = valid_values(pred, mask, "continuation velocity")
    target = valid_values(target.float(), mask, "continuation flow target")
    mse = masked_weighted_mean((pred - target).square(), mask, focus)
    return mse, historical_frequency(pred, target, mask, excluded_dims)


def robust_squared(value):
    return value / (torch.sqrt(1 + value) + 1)


def robust_vector(value):
    return robust_squared(value.square().sum(-1))


def components(noisy, timestep, pred, raw_action, mask, mean, std, fields, scales, spec):
    if (pred.shape != noisy.shape or pred.shape != raw_action.shape or pred.shape != mask.shape
            or pred.shape[1:] != (30, 60) or fields.shape != (len(pred), 7)):
        raise ValueError("Wrong TCP geometry or repeated metadata dimensions")
    valid = mask[..., :6].bool()
    index = torch.arange(30, device=pred.device)[None, :]
    trans = valid[..., :3].to(torch.int32).cumprod(1).bool() & (index < fields[:, 5:6])[..., None]
    rot = valid[..., 3:6].all(-1).to(torch.int32).cumprod(1).bool() & (index < fields[:, 6:7])
    contiguous = torch.cat((trans, rot[..., None].expand(-1, -1, 3)), -1)
    noisy = valid_values(noisy[..., :6].float(), contiguous, "noisy TCP")
    pred = valid_values(pred[..., :6], contiguous, "velocity TCP")
    raw_action = valid_values(raw_action[..., :6].float(), contiguous, "clean TCP")
    timestep = valid_values(timestep.float(), contiguous.any(dim=(1, 2))[:, None, None], "TCP timestep")
    clean = reconstruct_clean(noisy, timestep, pred)
    mu, sigma = mean[:, :6], std[:, :6] + ACTION_EPS
    actual = torch.where(contiguous, raw_action * sigma + mu, 0)
    estimate = torch.where(contiguous, clean * sigma + mu, 0)
    delta = (estimate[..., :3] - actual[..., :3]).cumsum(1)
    pred_rotation, true_rotation = so3_exp(estimate[..., 3:]), so3_exp(actual[..., 3:])
    rp = rt = torch.eye(3, dtype=torch.float32, device=delta.device)
    near, quiet = fields[:, 0].bool(), fields[:, 1].bool()
    axis = fields[:, 2:5]
    axis_ok = axis.square().sum(-1) > 0
    endpoints, waypoint, quiet_points, alignment = {}, [], [], []
    diagnostics = {}
    for h in range(1, 31):
        rp = pred_rotation[:, h - 1] @ rp
        rt = true_rotation[:, h - 1] @ rt
        if h not in c.HORIZONS and h not in WAYPOINTS:
            continue
        scale = next(scale for scale in c.HORIZONS if scale >= h)
        xyz_scale, rot_scale = scales[str(scale)]["xyz"], scales[str(scale)]["rotation"]
        d = delta[:, h - 1] / xyz_scale
        tv = trans[:, h - 1]
        rv = rot[:, h - 1]
        axis_error = F.smooth_l1_loss(d, torch.zeros_like(d), reduction="none")
        chord2 = (rp - rt).square().sum(dim=(-1, -2)) / (2 * rot_scale ** 2)
        r_error = robust_squared(chord2)
        xyz, orientation = masked_mean(axis_error, tv), masked_mean(r_error, rv)
        if h in c.HORIZONS:
            mix = spec["endpoint_xyz"]
            endpoints[h] = mix * xyz + (1 - mix) * orientation
            diagnostics.update({f"h{h}_xyz": xyz, f"h{h}_rotation": orientation,
                                f"h{h}_xyz_axes": tv.sum(), f"h{h}_rotation_windows": rv.sum()})
        if h in WAYPOINTS:
            waypoint.append(.5 * (xyz + orientation))
            quiet_points.append(.5 * (masked_mean(axis_error, tv & quiet[:, None])
                                       + masked_mean(r_error, rv & quiet)))
        if h in (3, 5, 8) and spec["mixture"][1]:
            axial = (d * axis).sum(-1, keepdim=True) * axis
            # At equal magnitudes transverse carries twice the weight of axial.
            directional = (2 * robust_vector(d - axial) + robust_vector(axial)) / 3
            xyz_near = torch.where(axis_ok, directional, robust_vector(d))
            alignment.append(.75 * masked_mean(xyz_near, tv.all(-1) & near)
                             + .25 * masked_mean(r_error, rv & near))
    endpoint = sum(endpoints[h] * weight for h, weight in zip(c.HORIZONS, spec["horizons"], strict=True))
    way = torch.stack(waypoint).mean()
    q = (quiet_points[2] + quiet_points[7]) / 4 + torch.stack(quiet_points).mean() / 2
    align = torch.stack(alignment).mean() if alignment else endpoint * 0
    terms = (endpoint, align, way, q)
    total = sum(weight * term for weight, term in zip(spec["mixture"], terms, strict=True))
    return dict(loss_geometry=total, geometry_endpoint=endpoint, geometry_near=align,
                geometry_waypoint=way, geometry_quiet=q, near_windows=near.sum(),
                quiet_windows=quiet.sum(), axis_fallback_windows=(near & ~axis_ok).sum(), **diagnostics)


def grad_norm(loss, output):
    gradient, = torch.autograd.grad(loss, output, retain_graph=True)
    return torch.linalg.vector_norm(gradient.detach().float())


class Objective(nn.Module):
    def __init__(self, mean, std, scales, run_id, initial=None, freq=1.):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32), persistent=False)
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32), persistent=False)
        if (self.mean.shape != (30, 60) or self.std.shape != self.mean.shape
                or not torch.isfinite(self.mean).all() or not torch.isfinite(self.std).all() or (self.std < 0).any()):
            raise ValueError("Invalid continuation normalization")
        c.parent.require(all(scales[str(h)][key] > 0 for h in c.HORIZONS for key in ("xyz", "rotation")),
                         "Missing positive physical scales")
        self.scales = scales
        self.spec = c.VARIANTS[run_id]
        self.calibration = None if initial is None else c.Calibration(initial, self.spec)
        self.freq = freq
        self.record = None

    def forward(self, *, noisy, timestep, velocity, target, mask, focus, excluded_dims,
                raw_action, fields, loss_choice, loss_score, choice, score, step):
        with torch.autocast(device_type=velocity.device.type, enabled=False):
            pred = velocity.float()
            fields = fields.repeat_interleave(c.REPEAT, dim=0)
            raw_action = raw_action.repeat_interleave(c.REPEAT, dim=0)
            mse, frequency = historical_flow_safe(pred, target, mask.bool(), focus, excluded_dims)
            terms = components(noisy, timestep, pred, raw_action, mask, self.mean, self.std,
                               fields, self.scales, self.spec)
            # One batched transfer for the per-update output-gradient guard statistics.
            norms = torch.stack((grad_norm(.5 * mse, pred), grad_norm(frequency, pred),
                                 grad_norm(terms["loss_geometry"], pred)))
            mse_norm, freq_norm, new_norm = norms.cpu().tolist()
            c.parent.require(torch.isfinite(norms).all().item(), "Nonfinite output-gradient norm")
            ratio = c.require_ratio(new_norm) / c.require_ratio(mse_norm)
            weight = 0. if self.calibration is None else self.calibration.observe(step, ratio)
            total = .5 * mse + self.freq * frequency + .5 * loss_choice + .5 * loss_score
            total = total + weight * terms["loss_geometry"]
            self.record = dict(step=step, mse_grad=mse_norm, frequency_grad=freq_norm, geometry_grad=new_norm,
                               frequency_ratio=freq_norm / mse_norm, geometry_ratio=ratio, effective_ratio=weight * ratio,
                               weight=weight, frequency_coefficient=self.freq, effective_frequency_grad=self.freq * freq_norm)
            if self.calibration is None:
                # The shared coefficient is measured against the original FFT,
                # including its finite padded inputs, on these train-only probes.
                reference_freq = historical_frequency(pred, target, mask.bool(), excluded_dims)
                ref_grad = float(grad_norm(reference_freq, pred).cpu())
                historical_ok = bool(torch.isfinite(reference_freq)) and math.isfinite(ref_grad)
                self.record.update(original_frequency_grad=ref_grad if historical_ok else None,
                                   original_frequency_ratio=ref_grad / mse_norm if historical_ok else None)
            if step <= 64 or step in (65, c.RAMP) or step % c.SAVE == 0:
                diagnostics = dict(loss_mse=mse, loss_freq=frequency, loss_choice=loss_choice, loss_score=loss_score,
                                   choice_grad=grad_norm(.5 * loss_choice, choice),
                                   score_grad=grad_norm(.5 * loss_score, score),
                                   supervised_gripper_rows=mask[..., 6].sum(), **terms)
                if step in c.OBSERVE or step in (c.FINALIZE, c.RAMP) or step % c.SAVE == 0:
                    diagnostics.update({f"{name}_grad": grad_norm(terms[name], pred)
                                        for name in ("geometry_endpoint", "geometry_near", "geometry_waypoint",
                                                     "geometry_quiet")})
                self.record.update(zip(diagnostics, torch.stack([x.detach().float() for x in diagnostics.values()])
                                        .cpu().tolist(), strict=True))
            c.parent.require(bool(torch.isfinite(total)), "Nonfinite continuation total loss")
            return dict(loss=total, loss_mse=mse, loss_freq=frequency, loss_l1=loss_choice,
                        loss_score=loss_score, geometry_weight=pred.new_tensor(weight), **terms)
