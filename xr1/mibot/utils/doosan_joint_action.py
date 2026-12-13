"""NumPy targets, transport and valid-only population statistics."""
from __future__ import annotations

import numpy as np

from mibot.utils.doosan_action_contract import ACTION_EPS, HORIZON, WIDTH, array_f32


def build_observation_relative_targets(q, gripper, anchors, observation, joint, grip,
                                       terminal, horizon=HORIZON, *, terminal_gripper=False, gripper_breaks=None):
    """Return full-grid targets, with one transition mask shared by J1–J6."""
    q = np.asarray(q, dtype=np.float64)
    gripper = np.asarray(gripper, dtype=np.float64)
    anchors = np.asarray(anchors)
    n = len(q)
    if (q.shape != (n, 6) or gripper.shape != (n,) or not 1 <= horizon <= HORIZON
            or not 0 <= terminal < n or anchors.ndim != 1
            or not np.issubdtype(anchors.dtype, np.integer)
            or np.any((anchors < 0) | (anchors > terminal))):
        raise ValueError("Invalid joint target dimensions or indices")
    observation, joint, grip = (np.asarray(m) for m in (observation, joint, grip))
    if any(m.shape != (n,) or m.dtype != np.bool_ for m in (observation, joint, grip)):
        raise ValueError("Invalid episode masks")
    rows = anchors[:, None] + np.arange(horizon)
    retained = rows < terminal
    safe = rows.clip(0, n - 1)
    usable = observation[anchors, None] & retained
    motion_mask = np.logical_and.accumulate(usable & joint[safe], axis=1)
    gripper_mask = observation[anchors, None] & (rows <= terminal if terminal_gripper else retained) & grip[safe]
    if gripper_breaks is not None:
        breaks = np.asarray(gripper_breaks)
        if breaks.shape != (n,) or breaks.dtype != np.bool_:
            raise ValueError("Invalid gripper reference gaps")
        # A gap row can have its own next-source label. Later exported rows no
        # longer occupy consecutive reference offsets from the original anchor.
        gripper_mask[:, 1:] &= np.logical_and.accumulate(~breaks[safe[:, :-1]], axis=1)
    targets = np.zeros((*rows.shape, WIDTH), dtype=np.float64)
    mask = np.zeros(targets.shape, dtype=bool)
    motion_rows, motion_steps = np.nonzero(motion_mask)
    targets[motion_rows, motion_steps, :6] = (
        q[rows[motion_rows, motion_steps] + 1] - q[anchors[motion_rows]]
    )
    targets[..., 6][gripper_mask] = gripper[safe[gripper_mask]]
    mask[..., :6] = motion_mask[..., None]
    mask[..., 6] = gripper_mask
    if not np.isfinite(targets).all() or not np.isin(targets[..., 6], [0, 1]).all():
        raise ValueError("Nonfinite or nonbinary valid target")
    return targets, mask


def validate_action_stats(mean, std):
    mean, std = map(array_f32, (mean, std))
    if any(a.shape != (HORIZON, WIDTH) or not np.isfinite(a).all() for a in (mean, std)):
        raise ValueError("Invalid joint normalization arrays")
    if np.any(std < 0) or np.any(mean[:, 7:]) or np.any(std[:, 7:]):
        raise ValueError("Invalid active scale or nonzero inactive normalization")
    return mean, std


def normalize_joint_targets(raw, mask, mean, std):
    mean, std = validate_action_stats(mean, std)
    raw, mask = np.asarray(raw), np.asarray(mask)
    if raw.shape != mask.shape or raw.shape[-2:] != mean.shape or mask.dtype != np.bool_:
        raise ValueError("Mismatched action/mask grid")
    neutral_raw = np.where(mask, raw, mean)
    normalized = array_f32((neutral_raw - mean) / (std + ACTION_EPS))
    if not np.isfinite(normalized).all():
        raise ValueError("Nonfinite normalized targets")
    return np.where(mask, normalized, np.float32(0))


def raw_reference(q):
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("Invalid raw six-joint reference")
    return q


def decode_joint_targets(normalized, raw_q, mean, std):
    mean, std = validate_action_stats(mean, std)
    normalized = np.asarray(normalized, dtype=np.float64)
    if normalized.shape != (HORIZON, WIDTH) or not np.isfinite(normalized[:, :7]).all():
        raise ValueError("Invalid predicted action grid")
    raw = normalized[:, :7] * (std[:, :7] + ACTION_EPS) + mean[:, :7]
    raw[:, :6] += raw_reference(raw_q)
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite decoded targets")
    return raw


def reanchor_joint_prefix(old_normalized, old_q, new_q, offset, length, mean, std, *,
                          old_valid, old_period, new_period):
    mean, std = validate_action_stats(mean, std)
    if (not all(np.isfinite(p) and p > 0 for p in (old_period, new_period))
            or old_period != new_period or not isinstance(offset, int)
            or not isinstance(length, int) or not 0 <= offset < HORIZON
            or not 0 <= length <= HORIZON - offset):
        raise ValueError("Incompatible prefix timing or horizon")
    old_normalized, old_valid = map(np.asarray, (old_normalized, old_valid))
    if old_normalized.shape != mean.shape or old_valid.shape != mean.shape or old_valid.dtype != np.bool_:
        raise ValueError("Invalid previous prediction grid")
    old_rows = slice(offset, offset + length)
    values = old_normalized[old_rows, :7]
    if not old_valid[old_rows, :7].all() or not np.isfinite(values).all():
        raise ValueError("Previous prediction has unavailable prefix rows")
    raw = values * (std[old_rows, :7] + ACTION_EPS) + mean[old_rows, :7]
    raw[:, :6] += raw_reference(old_q) - raw_reference(new_q)
    result = np.zeros((length, WIDTH), dtype="<f4")
    result[:, :7] = (raw - mean[:length, :7]) / (std[:length, :7] + ACTION_EPS)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite transported prefix")
    return result


class PopulationMoments:
    """Merge batch central moments using float64 and pairwise Welford updates."""
    def __init__(self):
        shape = (HORIZON, 7)
        self.count = np.zeros(shape, dtype=np.int64)
        self.mean = np.zeros(shape, dtype=np.float64)
        self.m2 = np.zeros(shape, dtype=np.float64)

    def update(self, values, mask):
        x, valid = np.asarray(values, dtype=np.float64), np.asarray(mask, dtype=bool)
        if x.shape != valid.shape or x.ndim != 3 or x.shape[1:] != self.count.shape:
            raise ValueError("Invalid statistics batch")
        if not np.isfinite(x[valid]).all():
            raise ValueError("Nonfinite supervised value in statistics")
        x = np.where(valid, x, 0)
        count = valid.sum(axis=0)
        mean = x.sum(axis=0) / np.maximum(count, 1)
        m2 = np.square(np.where(valid, x - mean, 0)).sum(axis=0)
        total = self.count + count
        delta = mean - self.mean
        self.mean += delta * count / np.maximum(total, 1)
        self.m2 += m2 + delta**2 * self.count * count / np.maximum(total, 1)
        self.count = total

    def finalize(self):
        if np.any(self.count == 0):
            raise ValueError(f"Zero-count active statistics cells: {np.argwhere(self.count == 0).tolist()}")
        return self.mean.copy(), np.sqrt(self.m2 / self.count)
