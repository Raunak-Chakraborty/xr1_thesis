#!/usr/bin/env python3
"""Paired CPU Cartesian metrics from verified saved predictions and qualified FK."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from mibot.utils.doosan_action_contract import checked_file, write_json
from mibot.utils.doosan_fk import rigid_transform, verify_calibration
from mibot.utils.doosan_joint_metrics import HORIZONS, cumulative_tcp_endpoints, paired_episode_bootstrap, pose_errors
from tools.evaluate_joint_relative import joint_export_metrics, verify_workstation_kit


def compare_saved(files, rows, chain):
    with np.load(files["historical_predictions"], allow_pickle=False) as raw:
        historic = {key: raw[key] for key in raw.files}
    with np.load(files["joint_predictions"], allow_pickle=False) as raw:
        joint = {key: raw[key] for key in raw.files}
    with np.load(files["target_side_export"], allow_pickle=False) as raw:
        measurements = {key: raw[key] for key in raw.files}
    ids = [row["window_id"] for row in rows]
    if any(source["window_id"].tolist() != ids for source in (historic, joint, measurements)):
        raise ValueError("Saved prediction or measured reference identities changed")
    n = len(rows)
    for key, shape in (("predicted_delta", (n, 30, 6)), ("target_delta", (n, 30, 6)),
                       ("action_mask", (n, 30, 6))):
        if historic[key].shape != shape:
            raise ValueError(f"Invalid historical TCP export: {key}")
    for key, shape in (("tcp_anchor", (n, 4, 4)), ("tcp_future", (n, 30, 4, 4)),
                       ("tcp_measurement_valid", (n, 30)), ("adapter_mask", (n, 30, 60))):
        if measurements[key].shape != shape or ("valid" in key or "mask" in key) and measurements[key].dtype != np.bool_:
            raise ValueError(f"Invalid common reference grid: {key}")
    if joint["absolute_joint_and_gripper"].shape != (n, 30, 7) or historic["action_mask"].dtype != np.bool_:
        raise ValueError("Invalid joint prediction or historical masks")
    losses = np.full((n, 30, 3, 4), np.nan)
    common_masks = np.zeros((n, 30), dtype=bool)
    exclusions = {}
    for i, identity in enumerate(ids):
        mask = historic["action_mask"][i]
        tcp_valid = np.logical_and.accumulate(mask.all(axis=1))
        joint_valid = measurements["adapter_mask"][i, :, :6].all(axis=1)
        measurement_valid = measurements["tcp_measurement_valid"][i]
        common = tcp_valid & joint_valid & measurement_valid
        common_masks[i] = common
        exclusions[identity] = {
            "legacy_incomplete_prefix": np.flatnonzero(~tcp_valid).tolist(),
            "unqualified_joint_target": np.flatnonzero(~joint_valid).tolist(),
            "unqualified_measurement": np.flatnonzero(~measurement_valid).tolist(),
        }
        if not common.any():
            continue
        anchor = rigid_transform(measurements["tcp_anchor"][i])
        reference = rigid_transform(measurements["tcp_future"][i, common])
        # Stop once the last common endpoint has been prepared.
        effective_mask = mask & (np.arange(30)[:, None] <= np.flatnonzero(common)[-1])
        for kind, k in (("predicted_delta", 1), ("target_delta", 2)):
            poses, valid = cumulative_tcp_endpoints(anchor[:3, 3], anchor[:3, :3], historic[kind][i], effective_mask)
            if not valid[common].all():
                raise ValueError("Common mask conflicts with cumulative TCP rollout")
            losses[i, common, k] = pose_errors(poses[common], reference)
        joint_pose = chain(joint["absolute_joint_and_gripper"][i, common, :6])
        losses[i, common, 0] = pose_errors(joint_pose, reference)
    tasks = [None, *sorted({row["task"] for row in rows})]
    report = {}
    for task in tasks:
        subset = np.array([task is None or row["task"] == task for row in rows])
        summary = {}
        for horizon in HORIZONS:
            j = horizon - 1
            keep = common_masks[:, j] & subset
            episodes = [rows[i]["episode"] for i in np.flatnonzero(keep)]
            selected = losses[keep, j]
            summary[str(horizon)] = {column: {
                "joint_mean": float(selected[:, 0, k].mean()) if len(selected) else None,
                "legacy_tcp_mean": float(selected[:, 1, k].mean()) if len(selected) else None,
                "legacy_target_vs_measurement_mean": float(selected[:, 2, k].mean()) if len(selected) else None,
                "paired_by_episode": paired_episode_bootstrap(selected[:, 0, k], selected[:, 1, k], episodes),
            } for k, column in enumerate(("position_m", "lateral_xy_m", "axial_z_m", "rotation_rad"))}
        report["all" if task is None else task] = summary
    return {"schema": "xr1_joint_tcp_paired_val476_v1", "common_endpoints_by_row": common_masks.sum(axis=0).tolist(),
            "window_exclusions_zero_based": exclusions, "by_task": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("kit-manifest", "kit-sha256", "fk-qualification", "fk-qualification-sha256",
                "calibration", "calibration-sha256", "output"):
        parser.add_argument("--" + key, required=True, type=Path if key == "output" else str)
    args = parser.parse_args()
    files, rows, spec = verify_workstation_kit(args.kit_manifest, args.kit_sha256)
    if (spec.get("historical_normalization_and_masks_preserved") is not True
            or spec.get("legacy_motion_units") != ["m", "rad"]):
        raise ValueError("Historical prediction artifact export is unqualified")
    fk = json.loads(checked_file(args.fk_qualification, args.fk_qualification_sha256).read_bytes())
    calibration, chain = verify_calibration(args.calibration, args.calibration_sha256)
    if (fk.get("schema") != "xr1_measured_fk_qualification_v1" or fk.get("status") != "PASS"
            or fk.get("calibration_sha256") != args.calibration_sha256
            or fk.get("tolerances") != calibration["tolerances"]
            or not all(fk["by_split"][split]["passed"] for split in ("train", "val"))):
        raise ValueError("Paired Cartesian metrics require qualified measured-q FK")
    if spec.get("timestamps_export_qualified") is not True:
        with np.load(files["target_side_export"], allow_pickle=False) as export:
            if {"timestamps", "qualified_max_gap_seconds"} & set(export.files):
                raise ValueError("Target export timing lacks workstation qualification")
    joint_export_metrics(files, rows)
    report = compare_saved(files, rows, chain)
    report.update(kit_manifest_sha256=args.kit_sha256, fk_qualification_sha256=args.fk_qualification_sha256)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
