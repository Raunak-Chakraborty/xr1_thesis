#!/usr/bin/env python3
"""CPU-only FK on existing VAL476 predictions and a qualified M1013 calibration."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mibot.utils import joint_expanded_contract as c
from mibot.utils.doosan_fk import measured_fk_metrics, verify_calibration
from mibot.utils.doosan_joint_metrics import HORIZONS, pose_errors, rotvec_to_matrix


def evaluate(results, val, calibration_path, calibration_sha, qualification_path, qualification_sha, output):
    calibration, chain = verify_calibration(calibration_path, calibration_sha)
    c.require(c.sha(qualification_path) == qualification_sha, "Unreviewed measured FK evidence")
    proof = c.read(qualification_path)
    c.require(proof.get("schema") == "xr1_measured_fk_qualification_v1" and proof.get("status") == "PASS"
              and proof["calibration_sha256"] == calibration_sha and proof["tolerances"] == calibration["tolerances"]
              and all(proof["by_split"][split]["passed"] for split in ("train", "val")),
              "Joint FK requires independent train and validation measured-q/TCP qualification")
    val = val.resolve(strict=True)
    c.require(val.name == "val", "Only the frozen val split may be opened")
    inventory = c.read(c.KIT / "reference/evaluator/local_preflight.json")["validation_json_sha256"]
    c.verify_files(val, inventory)
    path = c.KIT / "reference/evaluator/selection476.json"
    c.require(c.sha(path) == c.SELECTION_SHA, "Original VAL476 selection changed")
    windows = c.read(path)["windows"]
    audit = c.read(c.verify_sidecar(results / "audit.json"))
    c.require(audit["schema"] == "xr1-joint-expanded-val476-result-v2"
              and audit["representation"] == c.REPRESENTATION and audit["stage"] == "val476"
              and audit["windows"] == len(windows), "Wrong joint result identity")
    c.verify_files(results, audit["prediction_sha256"] | {"metrics.json": audit["metrics_sha256"]})
    cache = {}
    endpoints = {h: [] for h in HORIZONS}
    observed, measured_poses = [], []
    for i, window in enumerate(windows, 1):
        ep = window["episode_relative"]
        if ep not in cache:
            obj = c.read(val / ep)
            p = obj["proprios"]
            cache[ep] = tuple(np.asarray(p[key], dtype=np.float64) for key in ("joint_pos", "tcp_pos", "tcp_rotvec"))
        q, tcp, rv = cache[ep]
        frame = window["frame_index"]
        with np.load(results / f"window_{i:03d}.npz", allow_pickle=False) as data:
            c.require(data["sample_index"].item() == window["sample_index"] and data["seed"].item() == window["seed"]
                      and np.array_equal(data["observation_q_rad"], q[frame]), "Frozen FK window identity changed")
            for h in HORIZONS:
                if not data["common_mask"][h - 1, :6].all():
                    continue
                j = frame + h
                c.require(j < len(q) and np.allclose(data["target_observation_relative_rad_and_gripper"][h-1, :6],
                                                     q[j] - q[frame], rtol=0, atol=1e-14), "FK joint oracle changed")
                pose = np.eye(4)
                pose[:3, 3], pose[:3, :3] = tcp[j], rotvec_to_matrix(rv[j])
                observed.append(q[j])
                measured_poses.append(pose)
                predicted = data["prediction_absolute_rad_and_gripper"][h-1, :6]
                endpoints[h].append(pose_errors(chain(predicted), pose))
    verified = measured_fk_metrics(chain, np.asarray(observed), np.asarray(measured_poses), calibration["tolerances"])
    c.require(verified["passed"], "Calibration did not meet its measured-q tolerances on these endpoints")
    c.exclusive_json(output, dict(
        schema="xr1-joint-expanded-fk-val476-v2", result_sha256=c.sha(results / "audit.json"),
        calibration_sha256=calibration_sha, qualification_sha256=qualification_sha, measured_q=verified,
        columns=["xyz_error_m", "xy_error_m", "z_error_m", "orientation_error_rad"],
        endpoints={str(h): dict(count=len(values), mean=np.mean(values, axis=0).tolist() if values else None)
                   for h, values in endpoints.items()},
    ))
    c.write_sidecar(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "val", "calibration", "qualification", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--calibration-sha256", required=True)
    parser.add_argument("--qualification-sha256", required=True)
    args = parser.parse_args()
    evaluate(args.results, args.val, args.calibration, args.calibration_sha256,
             args.qualification, args.qualification_sha256, args.output)
