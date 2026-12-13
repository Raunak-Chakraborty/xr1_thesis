"""Offline FK math and measured-q qualification for externally verified calibration."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mibot.utils.doosan_action_contract import JOINT_ORDER, checked_file, contained, file_sha
from mibot.utils.doosan_joint_metrics import pose_errors, rotvec_to_matrix


def rigid_transform(values):
    value = np.asarray(values, dtype=np.float64)
    if value.shape[-2:] != (4, 4):
        raise ValueError("Invalid rigid transform shape")
    rotation = value[..., :3, :3]
    if (not np.isfinite(value).all()
            or not np.allclose(value[..., 3, :], [0, 0, 0, 1], atol=1e-10, rtol=0)
            or not np.allclose(np.swapaxes(rotation, -1, -2) @ rotation, np.eye(3), atol=1e-8, rtol=0)
            or not np.allclose(np.linalg.det(rotation), 1, atol=1e-8, rtol=0)):
        raise ValueError("Invalid rigid transform")
    return value


class CalibratedChain:
    """Fixed local transforms followed by axis rotations, then flange and TCP."""
    def __init__(self, base, joint_frames, axes, signs, zero_angles, flange, tool):
        self.base, self.frames, self.flange, self.tool = map(rigid_transform, (base, joint_frames, flange, tool))
        self.axes, self.signs, self.zero = (np.asarray(v, dtype=np.float64) for v in (axes, signs, zero_angles))
        if (self.frames.shape != (6, 4, 4) or any(t.shape != (4, 4) for t in (self.base, self.flange, self.tool))
                or self.axes.shape != (6, 3) or self.signs.shape != (6,) or self.zero.shape != (6,)
                or not np.allclose(np.linalg.norm(self.axes, axis=1), 1, atol=1e-8, rtol=0)
                or not np.isin(self.signs, [-1, 1]).all() or not np.isfinite(self.zero).all()):
            raise ValueError("Invalid calibrated joint chain")

    def __call__(self, q):
        q = np.asarray(q, dtype=np.float64)
        if q.shape[-1:] != (6,) or not np.isfinite(q).all():
            raise ValueError("FK requires finite measured-order radians")
        pose = np.broadcast_to(self.base, (*q.shape[:-1], 4, 4)).copy()
        for i in range(6):
            rot = np.broadcast_to(np.eye(4), pose.shape).copy()
            rot[..., :3, :3] = rotvec_to_matrix((q[..., i, None] * self.signs[i] + self.zero[i]) * self.axes[i])
            pose = pose @ self.frames[i] @ rot
        return pose @ self.flange @ self.tool


def verify_calibration(manifest, sha):
    path = checked_file(manifest, sha).resolve(strict=True)
    data = json.loads(path.read_bytes())
    if (data.get("schema") != "xr1_m1013_fk_calibration_v1" or data.get("robot") != "Doosan M1013"
            or data.get("joint_order") != list(JOINT_ORDER) or data.get("angle_unit") != "rad"
            or data.get("translation_unit") != "m" or data.get("measurement_frame") != "registered_measured_tcp"):
        raise ValueError("Unqualified M1013 FK conventions")
    for item in ("kinematic_model", "base_transform", "flange_tool_tcp", "joint_conventions",
                 "synchronization", "acceptance_tolerances"):
        evidence = data["provenance"][item]
        checked_file(contained(path.parent, evidence["path"]), evidence["sha256"])
    tolerances = data["tolerances"]
    if set(tolerances) != {"position_m", "orientation_rad"} or not all(
        type(x) in (float, int) and np.isfinite(x) and x > 0 for x in tolerances.values()
    ):
        raise ValueError("Missing predeclared FK tolerances")
    return data, CalibratedChain(**data["chain"])


def measured_fk_metrics(chain, q, measured, tolerances):
    q = np.asarray(q)
    measured = rigid_transform(measured)
    if q.ndim != 2 or len(q) == 0 or measured.shape != (len(q), 4, 4):
        raise ValueError("FK needs synchronized measured q/TCP pairs")
    errors = pose_errors(chain(q), measured)[:, [0, 3]]
    threshold = np.array([tolerances["position_m"], tolerances["orientation_rad"]])
    return {"samples": len(q), "quantiles_50_95_99_100_position_m_orientation_rad":
            np.quantile(errors, [.5, .95, .99, 1], axis=0).tolist(),
            "violations": (errors > threshold).sum(axis=0).tolist(),
            "passed": bool(np.all(errors <= threshold))}
