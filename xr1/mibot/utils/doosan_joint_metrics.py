"""Independent joint oracle and target-side offline metrics."""
from __future__ import annotations

import numpy as np

HORIZONS = (3, 5, 6, 8, 30)
GRIPPER_THRESHOLD = 0.5


def rotvec_to_matrix(vector):
    r = np.asarray(vector, dtype=np.float64)
    if r.shape[-1:] != (3,) or not np.isfinite(r).all():
        raise ValueError("Invalid spatial rotation vector")
    a, b, c = np.moveaxis(r, -1, 0)
    z = np.zeros_like(a)
    k = np.stack((z, -c, b, c, z, -a, -b, a, z), axis=-1).reshape(*r.shape[:-1], 3, 3)
    theta = np.linalg.norm(r, axis=-1)[..., None, None]
    return np.eye(3) + np.sinc(theta / np.pi) * k + 0.5 * np.sinc(theta / (2 * np.pi))**2 * (k @ k)


def rotation_distance(first, second):
    relative = np.asarray(first) @ np.swapaxes(np.asarray(second), -2, -1)
    skew = relative - np.swapaxes(relative, -2, -1)
    sin = 0.5 * np.linalg.norm(skew[..., (2, 0, 1), (1, 2, 0)], axis=-1)
    cos = 0.5 * (np.trace(relative, axis1=-2, axis2=-1) - 1)
    return np.arctan2(sin, np.clip(cos, -1, 1))


def joint_oracle(measured_q, measured_grip, frame, observation_valid, joint_valid, gripper_valid):
    """Enumerate the original untrimmed view and use the measured next grip."""
    q = np.asarray(measured_q, dtype=np.float64)
    grip = np.asarray(measured_grip, dtype=np.float64).reshape(-1)
    n = len(q)
    if (q.shape != (n, 6) or grip.shape != (n,) or not 0 <= frame < n
            or any(np.shape(mask) != (n,) for mask in (observation_valid, joint_valid, gripper_valid))):
        raise ValueError("Invalid evaluation observation sequence")
    out = np.zeros((30, 60), dtype=np.float64)
    mask = np.zeros(out.shape, dtype=bool)
    reason = []
    connected = bool(observation_valid[frame])
    for step in range(30):
        current = frame + step
        if current + 1 >= n:
            reason.append("no_next_observation")
            continue
        if not observation_valid[frame]:
            reason.append("invalid_anchor")
            continue
        connected = connected and bool(joint_valid[current])
        if connected:
            for joint in range(6):
                out[step, joint] = q[current + 1, joint] - q[frame, joint]
                mask[step, joint] = True
        if gripper_valid[current]:
            out[step, 6] = grip[current + 1]
            mask[step, 6] = True
        reason.append("valid" if connected and gripper_valid[current] else
                      "unresolved_joint_path_and_gripper" if not connected and not gripper_valid[current] else
                      "unresolved_joint_path" if not connected else "invalid_gripper_target")
    if not np.isfinite(out[mask]).all() or not np.isin(out[mask[:, 6], 6], [0, 1]).all():
        raise ValueError("Oracle validity contradicts measurements")
    return out, mask, reason


def _means(error, mask, axis):
    count = mask.sum(axis=axis)
    total = np.where(mask, error, 0).sum(axis=axis)
    value = np.divide(total, count, out=np.zeros_like(total, dtype=float), where=count > 0)
    return np.where(count > 0, value, None).tolist(), count.tolist()


def _joint_error(error, mask):
    rad, count = _means(error, mask, axis=tuple(range(error.ndim - 1)))
    deg = [None if value is None else float(np.degrees(value)) for value in rad]
    return {"mae_rad": rad, "mae_deg": deg, "count_per_joint": count}


def gripper_metrics(prediction, target, valid, anchor_held):
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    valid = np.asarray(valid, dtype=bool)
    anchor_held = np.asarray(anchor_held, dtype=bool)
    if (prediction.shape != target.shape or target.shape != valid.shape or target.ndim != 2
            or anchor_held.shape != (len(target),) or not np.isfinite(prediction[valid]).all()
            or not np.isin(target[valid], (0, 1)).all()):
        raise ValueError("Invalid next-state gripper metrics inputs")
    called_open = prediction >= GRIPPER_THRESHOLD
    held = valid & (target == 0)
    fully_known = np.logical_and.accumulate(valid, axis=1)
    prior_held = np.c_[np.ones(len(target), dtype=bool), np.logical_and.accumulate(held, axis=1)[:, :-1]]
    release = (target == 1) & fully_known & prior_held & anchor_held[:, None]
    early_denominator = release.any(axis=1)
    before_release = np.flip(np.cumsum(np.flip(release, axis=1), axis=1), axis=1) > 0
    early = (called_open & held & before_release).any(axis=1)
    false_open, held_rows = int((held & called_open).sum()), int(held.sum())
    recalled, releases = int((release & called_open).sum()), int(release.sum())
    early_open, release_windows = int((early & early_denominator).sum()), int(early_denominator.sum())
    return {"threshold": GRIPPER_THRESHOLD, "false_open_rows": false_open,
            "held_rows": held_rows, "false_open_rate": false_open / held_rows if held_rows else None,
            "first_release_rows": releases, "first_release_recalled": recalled,
            "release_recall": recalled / releases if releases else None,
            "early_open_windows": early_open, "windows_with_known_first_release": release_windows,
            "early_open_rate": early_open / release_windows if release_windows else None,
            "valid_gripper_rows": int(valid.sum())}


def joint_metrics(predicted_absolute, observed_q, oracle, mask, anchor_held):
    pred, q, delta, mask = map(np.asarray, (predicted_absolute, observed_q, oracle, mask))
    if (q.shape != (len(pred), 6) or pred.shape != (len(q), 30, 7) or delta.shape != (len(q), 30, 60)
            or mask.shape != delta.shape or mask.dtype != np.bool_):
        raise ValueError("Invalid joint evaluation grid")
    valid = mask[..., :6]
    with np.errstate(invalid="ignore"):
        error = np.abs(pred[..., :6] - (q[:, None, :] + delta[..., :6]))
    stationary = np.abs(delta[..., :6])
    if not np.isfinite(error[valid]).all() or not np.isfinite(stationary[valid]).all():
        raise ValueError("Nonfinite qualified joint predictions or errors")
    held = np.logical_and.accumulate(mask[..., 6] & (delta[..., 6] == 0), axis=1)
    held &= np.asarray(anchor_held, dtype=bool)[:, None]

    def summary(rows=slice(None), selected=valid):
        chosen = selected[:, rows, :]
        return {"joint": _joint_error(error[:, rows, :], chosen),
                "stationary": _joint_error(stationary[:, rows, :], chosen)}

    return {
        "all": summary(), "endpoint_horizons": {str(h): summary(h - 1) for h in HORIZONS},
        "rows_6_through_10": summary(slice(5, 10)), "held_target_prefix": summary(selected=valid & held[..., None]),
        "windows": len(q), "windows_with_joint_target": int(valid.any(axis=(1, 2)).sum()),
        "gripper": gripper_metrics(pred[..., 6], delta[..., 6], mask[..., 6], anchor_held),
    }


def derivative_diagnostics(predicted, measured, timestamps, valid, *, qualified_max_gap_seconds):
    """Use actual registered timestamps only; higher derivatives use midpoint times."""
    if timestamps is None or qualified_max_gap_seconds is None:
        return {"status": "unavailable_without_qualified_per_frame_timing"}
    pred, truth, time, mask = map(np.asarray, (predicted, measured, timestamps, valid))
    if (pred.shape != truth.shape or pred.shape != mask.shape or pred.ndim != 2 or pred.shape[1] != 6
            or mask.dtype != np.bool_ or time.shape != (len(pred),)
            or not np.isfinite(qualified_max_gap_seconds) or qualified_max_gap_seconds <= 0):
        raise ValueError("Invalid derivative inputs")
    result = {"status": "qualified_actual_timestamps"}
    for kind in ("velocity_rad_s", "acceleration_rad_s2", "jerk_rad_s3"):
        dt = np.diff(time)
        edge = np.isfinite(dt) & (dt > 0) & (dt <= qualified_max_gap_seconds)
        mask = mask[1:] & mask[:-1] & edge[:, None]
        with np.errstate(invalid="ignore"):
            pred = np.diff(pred, axis=0) / np.where(edge[:, None], dt[:, None], 1)
            truth = np.diff(truth, axis=0) / np.where(edge[:, None], dt[:, None], 1)
            time = time[:-1] + dt / 2
        if not np.isfinite(pred[mask]).all() or not np.isfinite(truth[mask]).all():
            raise ValueError("Nonfinite qualified derivative")
        error, count = _means(np.abs(pred - truth), mask, axis=0)
        pred_magnitude, _ = _means(np.abs(pred), mask, axis=0)
        truth_magnitude, _ = _means(np.abs(truth), mask, axis=0)
        result[kind] = {"mae": error, "count_per_joint": count,
                        "mean_abs_prediction": pred_magnitude, "mean_abs_measurement": truth_magnitude}
    return result


def cumulative_tcp_endpoints(tcp_anchor_xyz, tcp_anchor_rot, deltas, mask):
    """Base-frame translations and left-composed spatial SO(3) increments."""
    xyz = np.asarray(tcp_anchor_xyz, dtype=np.float64).copy()
    rot = np.asarray(tcp_anchor_rot, dtype=np.float64).copy()
    deltas, mask = map(np.asarray, (deltas, mask))
    if xyz.shape != (3,) or rot.shape != (3, 3) or deltas.shape != (30, 6) or mask.shape != deltas.shape:
        raise ValueError("Invalid accumulated TCP inputs")
    if not np.isfinite(xyz).all() or not np.isfinite(rot).all() or mask.dtype != np.bool_:
        raise ValueError("Invalid measured TCP anchor or validity mask")
    eligible = np.logical_and.accumulate(mask.all(axis=1))
    poses = np.full((30, 4, 4), np.nan)
    for row in np.flatnonzero(eligible):
        xyz += deltas[row, :3]
        rot = rotvec_to_matrix(deltas[row, 3:]) @ rot
        poses[row] = np.eye(4)
        poses[row, :3, 3] = xyz
        poses[row, :3, :3] = rot
    if not np.isfinite(poses[eligible]).all():
        raise ValueError("Nonfinite qualified TCP rollout")
    return poses, eligible


def pose_errors(predicted, measured):
    delta = predicted[..., :3, 3] - measured[..., :3, 3]
    return np.stack((np.linalg.norm(delta, axis=-1), np.linalg.norm(delta[..., :2], axis=-1),
                     np.abs(delta[..., 2]), rotation_distance(predicted[..., :3, :3], measured[..., :3, :3])), axis=-1)


def paired_episode_bootstrap(first, second, episodes, *, seed=6271818, replicates=2000):
    """Paired window-weighted mean differences, resampling whole episodes."""
    a, b = map(lambda value: np.asarray(value, dtype=np.float64), (first, second))
    ids = np.asarray(episodes)
    if a.ndim != 1 or a.shape != b.shape or ids.shape != a.shape or replicates < 1:
        raise ValueError("Invalid paired bootstrap data")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite qualified paired errors")
    distinct, groups = np.unique(ids, return_inverse=True)
    if not len(distinct):
        return {"episodes": 0, "rows": 0, "mean_difference": None, "ci95": None}
    counts = np.bincount(groups)
    total = np.bincount(groups, weights=a - b)
    if len(distinct) >= 2:
        rng = np.random.default_rng(seed)
        draws = rng.integers(len(distinct), size=(replicates, len(distinct)))
        interval = np.quantile(total[draws].sum(axis=1) / counts[draws].sum(axis=1), [.025, .975]).tolist()
    else:
        interval = None
    return {"episodes": len(distinct), "rows": len(a), "mean_difference": float(total.sum() / len(a)),
            "ci95": interval, "seed": seed, "replicates": replicates,
            "per_episode": {str(x): {"rows": int(c), "mean_difference": float(s / c)}
                            for x, c, s in zip(distinct, counts, total, strict=True)}}
