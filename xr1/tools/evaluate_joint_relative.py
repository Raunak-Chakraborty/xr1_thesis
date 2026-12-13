#!/usr/bin/env python3
"""Verify frozen workstation input parity and score a reviewed joint export."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from mibot.utils.doosan_action_contract import (
    JOINT, checked_file, contained, file_sha, require_sha, validate_action_contract, write_json,
)
from mibot.utils.doosan_checkpoint_dispatch import RECEIPT_SCHEMA, validate_run_identity
from mibot.utils.doosan_joint_metrics import derivative_diagnostics, joint_metrics, joint_oracle

VAL476 = "90d90e94c370990a874dd51becf6cd1c9c8e9fb31efa608b4f1612bb6595ac96"
INPUT_HASH_FIELDS = ("token_sha256", "pixel_sha256", "state_sha256", "processor_sha256",
                     "noise_sha256", "action_input_sha256")
GENERATION_MASK = [[1] * 7 + [0] * 53 for _ in range(30)]


def generate_verified_window(row, observation_inputs, fingerprint, generate):
    """Call a reviewed generator with the qualified observation-only payload.

    The workstation bridge supplies its actual historical fingerprint function
    and generator. Neither targets nor target masks are arguments to this adapter.
    """
    if observation_inputs.keys() & {"labels", "vlm_action_target", "vlm_action_mask", "vlm_action_actual_length",
                                     "joint_validity", "target_validity"}:
        raise ValueError("Target-side fields in generation inputs")
    action, mask = (observation_inputs[key] for key in ("action", "action_mask"))
    if hasattr(action, "detach"):
        action, mask = action.detach().float().cpu().numpy(), mask.detach().cpu().numpy()
    if (row["prefix_length"] != 0 or observation_inputs.get("prefix_length", 0) != 0
            or np.asarray(mask).tolist() != [GENERATION_MASK]
            or np.shape(action) != (1, 30, 60) or np.any(action)):
        raise ValueError("Historical inputs disagree with the observation-only zero-prefix contract")
    fingerprints = fingerprint(observation_inputs, row["noise_seed"])
    if fingerprints != {key: require_sha(row[key]) for key in INPUT_HASH_FIELDS}:
        raise ValueError("Observation-only generation input fingerprints differ from the frozen window")
    return generate(observation_inputs.copy(), row["noise_seed"])


def verify_workstation_kit(manifest, approved_sha):
    path = checked_file(manifest, approved_sha).resolve(strict=True)
    spec = json.loads(path.read_bytes())
    if spec.get("schema") != "xr1_joint_val476_workstation_review_v1":
        raise ValueError("Workstation integration requires a reviewed real VAL476 kit")
    required = ("selection", "historical_evaluator", "historical_generation_inputs", "joint_generation_inputs",
                "historical_prediction_archive", "historical_normalization", "historical_predictions",
                "joint_predictions", "target_side_export", "generation_review",
                "joint_checkpoint_dispatch", "joint_export_adapter")
    files = {k: checked_file(contained(path.parent, spec["files"][k]["path"]), spec["files"][k]["sha256"])
             for k in required}
    if file_sha(files["selection"]) != VAL476:
        raise ValueError("Frozen VAL476 selection bytes do not match")
    if (spec.get("representation") != JOINT or spec.get("prefix_mode") != "zero"
            or spec.get("future_validity_used_by_generation") is not False
            or spec.get("target_perturbation_preserves_inputs_and_predictions") is not True):
        raise ValueError("Generation-side target independence is unqualified")
    dispatch = json.loads(files["joint_checkpoint_dispatch"].read_bytes())
    if (dispatch.get("schema") != RECEIPT_SCHEMA or dispatch.get("representation") != JOINT
            or type(dispatch.get("global_step")) is not int or dispatch["global_step"] < 1):
        raise ValueError("Workstation generation requires a qualified joint checkpoint dispatch receipt")
    require_sha(dispatch["checkpoint_sha256"])
    validate_action_contract(dispatch["action_contract"], dispatch["identity"]["action_contract"])
    validate_run_identity(dispatch["identity"])
    legacy = json.loads(files["historical_generation_inputs"].read_bytes())
    candidate = json.loads(files["joint_generation_inputs"].read_bytes())
    if legacy != candidate:
        raise ValueError("Frozen generation input mismatch; paired comparison blocked")
    if len(legacy) != 476 or len({row["window_id"] for row in legacy}) != 476:
        raise ValueError("Frozen validation identity inventory mismatch")
    for row in legacy:
        if (row["prefix_length"] != 0 or row["generation_mask"] != GENERATION_MASK
                or len(row["camera_order"]) != 2 or len(set(row["camera_order"])) != 2
                or type(row["noise_seed"]) is not int or type(row["frame"]) is not int
                or row["frame"] < 0 or not row["suite"] or not row["episode"] or not row["task"]):
            raise ValueError("Historical generation contract differs from candidate requirement")
        for key in INPUT_HASH_FIELDS:
            require_sha(row[key])
    return files, legacy, spec


def joint_export_metrics(files, rows):
    with np.load(files["joint_predictions"], allow_pickle=False) as data:
        predicted = data["absolute_joint_and_gripper"]
        prediction_ids = data["window_id"].tolist()
    with np.load(files["target_side_export"], allow_pickle=False) as data:
        target = {key: data[key] for key in data.files}
    ids = [row["window_id"] for row in rows]
    if prediction_ids != ids or target["window_id"].tolist() != ids:
        raise ValueError("Export does not preserve all original VAL476 identities")
    n = len(rows)
    if predicted.shape != (n, 30, 7):
        raise ValueError("Joint export lacks the frozen generation grid")
    for key in ("observation_valid", "joint_valid", "gripper_valid", "adapter_mask"):
        if target[key].dtype != np.bool_:
            raise ValueError(f"{key} must be a binary bool mask")
    if (target["q"].shape != (n, 31, 6) or any(target[k].shape != (n, 31) for k in
            ("gripper", "observation_valid", "joint_valid", "gripper_valid"))
            or target["adapter_mask"].shape != (n, 30, 60) or target["adapter_raw"].shape != (n, 30, 60)
            or target["observation_count"].shape != (n,) or not np.issubdtype(target["observation_count"].dtype, np.integer)
            or np.any((target["observation_count"] < 1) | (target["observation_count"] > 31))
            or ("timestamps" in target and target["timestamps"].shape != (n, 31))):
        raise ValueError("Bad VAL476 target-side grid")
    oracle, masks, reasons, timing = [], [], [], []
    for i, count in enumerate(target["observation_count"]):
        q, grip, observation, joint, gripper = (target[k][i, :count] for k in
                                                ("q", "gripper", "observation_valid", "joint_valid", "gripper_valid"))
        expected, mask, codes = joint_oracle(q, grip, 0, observation, joint, gripper)
        if not np.array_equal(mask, target["adapter_mask"][i]) or not np.array_equal(expected[mask], target["adapter_raw"][i][mask]):
            raise ValueError(f"Independent oracle disagrees: {ids[i]}")
        oracle.append(expected)
        masks.append(mask)
        reasons.append({"window_id": ids[i], "reasons": codes})
        ts = target.get("timestamps")
        gap = target.get("qualified_max_gap_seconds")
        if ts is not None and gap is not None:
            measured = q
            path = np.r_[q[:1], predicted[i, :count - 1, :6]]
            path_mask = np.r_[np.full((1, 6), bool(observation[0])), mask[:count - 1, :6]]
            timing.append(derivative_diagnostics(path, measured, ts[i, :count], path_mask,
                                                 qualified_max_gap_seconds=float(gap)))
    oracle, masks = np.asarray(oracle), np.asarray(masks)
    q = target["q"][:, 0]
    held = target["gripper"][:, 0] == 0

    def summary(indices):
        return joint_metrics(predicted[indices], q[indices], oracle[indices], masks[indices], held[indices])

    full = summary(np.arange(n))
    groups = {}
    for key in ("task", "episode", "suite"):
        groups[key] = {value: summary([i for i, row in enumerate(rows) if row[key] == value])
                       for value in sorted({row[key] for row in rows})}
    from mibot.utils.doosan_joint_metrics import paired_episode_bootstrap

    abs_error = np.abs(predicted[..., :6] - (q[:, None] + oracle[..., :6]))
    stationary = np.abs(oracle[..., :6])
    bootstraps = {}
    for task in [None, *groups["task"]]:
        subset = np.asarray([task is None or row["task"] == task for row in rows])
        indices = np.nonzero(masks[..., :6] & subset[:, None, None])
        bootstraps[task if task is not None else "all"] = paired_episode_bootstrap(
            abs_error[indices], stationary[indices], [rows[i]["episode"] for i in indices[0]],
        )
    return {"schema": "xr1_joint_val476_metrics_v1", "prefix_mode": "zero", "joint_space": full,
            "groups": groups, "joint_paired_against_stationary_rad": bootstraps, "exclusions": reasons,
            "timing_diagnostics": ({ids[i]: v for i, v in enumerate(timing)} if timing else
                                   {"status": "unavailable_without_qualified_per_frame_timing"})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit-manifest", required=True)
    parser.add_argument("--kit-sha256", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    files, rows, spec = verify_workstation_kit(args.kit_manifest, args.kit_sha256)
    if args.output:
        if spec.get("timestamps_export_qualified") is not True:
            # Time derivatives are absent unless the reviewed adapter attests
            # synchronized actual controller timestamps and its thresholds.
            with np.load(files["target_side_export"], allow_pickle=False) as export:
                if {"timestamps", "qualified_max_gap_seconds"} & set(export.files):
                    raise ValueError("Provided timing data lacks workstation timing qualification")
        result = joint_export_metrics(files, rows)
        result["kit_manifest_sha256"] = args.kit_sha256
        write_json(args.output, result)
    print("VAL476_WORKSTATION_INPUT_CONTRACT=VERIFIED")


if __name__ == "__main__":
    main()
