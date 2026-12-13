"""Small FP64 M1013 branch. The parent's flow and endpoint math stay unchanged."""
import torch
from torch import nn

from mibot.utils.doosan_action_contract import ACTION_EPS
from mibot.utils.expanded_flow import reconstruct_clean, valid_values
from mibot.utils.joint_fk_contract import HORIZONS, RAMP

ROWS = tuple(h - 1 for h in HORIZONS)
AUX = ("fk_observation_q_rad", "fk_target_delta_rad", "fk_sample_identity")


def eligible_rows(mask):
    return mask[..., :6].bool().all(-1).cumprod(dim=1)[:, ROWS].bool()


class TorchChain(nn.Module):
    def __init__(self, chain):
        super().__init__()
        if chain.axes.tolist() != [[0, 0, 1]] * 6 or chain.signs.tolist() != [1] * 6 or chain.zero.any():
            raise ValueError("Expected fixed positive local-Z M1013 chain")
        for key in ("base", "frames", "flange", "tool"):
            self.register_buffer(key, torch.tensor(getattr(chain, key), dtype=torch.float64), persistent=False)

    def forward(self, q):
        if q.shape[-1] != 6:
            raise ValueError("FK requires six measured-order angles")
        cos, sin = q.cos(), q.sin()
        one, zero = torch.ones_like(q), torch.zeros_like(q)
        joint = torch.stack((cos, -sin, zero, zero, sin, cos, zero, zero,
                             zero, zero, one, zero, zero, zero, zero, one), -1)
        joint = joint.reshape(*q.shape, 4, 4)
        pose = self.base.to(q)
        for i in range(6):
            pose = pose @ self.frames[i].to(q) @ joint[..., i, :, :]
        return pose @ self.flange.to(q) @ self.tool.to(q)


def robust(z):
    # Equivalent to sqrt(1+z)-1, with precision around zero.
    return z / (torch.sqrt(1 + z) + 1)


class CartesianObjective(nn.Module):
    def __init__(self, chain, mean, std, scales, maximum):
        super().__init__()
        self.chain = TorchChain(chain)
        self.maximum = maximum
        for key, value in (("center", torch.as_tensor(mean, dtype=torch.float32)[list(ROWS), :6].double()),
                           ("scale", (torch.as_tensor(std, dtype=torch.float32)[list(ROWS), :6] + ACTION_EPS).double()),
                           ("position", torch.tensor(scales["position"], dtype=torch.float64)),
                           ("orientation", torch.tensor(scales["orientation"], dtype=torch.float64))):
            self.register_buffer(key, value, persistent=False)
        if any(t.shape != (3,) or not torch.isfinite(t).all() or (t <= 0).any()
               for t in (self.position, self.orientation)):
            raise ValueError("Invalid train-only FK scales")

    def forward(self, noisy, timestep, pred, mask, q, delta, step, *, diagnostics=False):
        if (pred.ndim != 3 or pred.shape[1:] != (30, 60) or pred.shape != noisy.shape
                or mask.shape != pred.shape or timestep.shape != (len(pred), 1, 1)
                or q.shape != (len(pred), 6) or delta.shape != (len(pred), 3, 6)
                or q.dtype != torch.float64 or delta.dtype != torch.float64):
            raise ValueError("Misaligned Cartesian supervision tensors")
        with torch.autocast(device_type=pred.device.type, enabled=False):
            valid = eligible_rows(mask)
            active = valid[..., None]
            velocity = valid_values(pred[:, ROWS, :6].float(), active, "FK velocity")
            xt = valid_values(noisy[:, ROWS, :6].float(), active, "FK noisy action")
            t = valid_values(timestep.float(), valid.any(1)[:, None, None], "FK timestep")
            reference = valid_values(q[:, None, :], active, "raw FK observation")
            target = valid_values(delta, active, "raw FK delta")
            clean = reconstruct_clean(xt, t, velocity)
            predicted = self.chain(reference + torch.where(active, clean.double() * self.scale + self.center, 0))
            measured = self.chain(reference + target)
            xyz = predicted[..., :3, 3] - measured[..., :3, 3]
            rot = predicted[..., :3, :3] - measured[..., :3, :3]
            xyz2 = xyz.square().sum(-1)
            rot2 = rot.square().sum((-1, -2)) / 2
            counts = valid.sum(0)
            n_horizons = (counts > 0).sum().clamp_min(1)

            def reduce(values):
                return ((torch.where(valid, values, 0).sum(0) / counts.clamp_min(1)).sum() / n_horizons).float()

            pos = reduce(robust(xyz2 / self.position.square()))
            ori = reduce(robust(rot2 / self.orientation.square()))
            result = dict(loss_fk=(pos + ori) * .5, loss_fk_position=pos, loss_fk_orientation=ori,
                          fk_weight=pos.new_tensor(self.maximum * min(1., (step + 1) / RAMP)))
            result.update({f"fk_h{h}_eligible": n for h, n in zip(HORIZONS, counts, strict=True)})
            if diagnostics:
                with torch.no_grad():
                    result.update(fk_x_m=reduce(xyz[..., 0].abs()), fk_y_m=reduce(xyz[..., 1].abs()),
                                  fk_z_m=reduce(xyz[..., 2].abs()), fk_xyz_m=reduce(xyz2.sqrt()),
                                  fk_xy_m=reduce(xyz[..., :2].square().sum(-1).sqrt()),
                                  fk_orientation_chordal=reduce(rot2.sqrt()))
        return result


def repeat_context(q, delta, repeat):
    return q.repeat_interleave(repeat, dim=0), delta.repeat_interleave(repeat, dim=0)


def output_gradient_norm(loss, velocity, *, retain_graph=True):
    grad, = torch.autograd.grad(loss, velocity, retain_graph=retain_graph)
    norm = float(torch.linalg.vector_norm(grad.float()))
    return norm
