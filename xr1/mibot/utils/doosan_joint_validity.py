"""Train-only joint validity policy and frozen schedule accounting."""
from __future__ import annotations

import json
from dataclasses import dataclass
from enum import IntFlag
from pathlib import Path

import numpy as np

from mibot.utils.doosan_action_contract import (
    BOUNDARIES, EFFECTIVE, JOINT_ORDER, MANIFEST, RECIPE, SCHEDULE, VALIDITY_POLICY,
    checked_file, contained, file_sha, require_sha, sha256,
)

SCHEDULE_DIR = "schedules/natural"
CONVERTER_COMMIT = "29776c5ddd4cf1e7d575612443e416d5e56d5b9d"
NOMINAL_PERIOD = 0.033300781
DRAWS = 1_158_816
NATURAL = 275_327
ORIGINAL = 289_703


class Reason(IntFlag):
    INVALID_ANCHOR_STATE = 1
    INVALID_Q_ENDPOINT = 2
    JOINT_DISCONTINUITY_CANDIDATE = 4
    TIMESTAMP_OR_RECORD_DISCONTINUITY = 8
    UNRESOLVED_HISTORICAL_ANOMALY = 16
    CONFIRMED_HISTORICAL_JOINT_ISSUE = 32
    QDOT_RESIDUAL_CANDIDATE = 64
    GRIPPER_NEXT_STATE_MISMATCH = 128
    TERMINAL = 256
    EPISODE_REVIEW_REQUIRED = 512
    EXPORTED_REFERENCE_GAP = 1024
    NONADJACENT_ACTION_TARGET = 2048
    INVALID_ORIGINAL_GRIPPER_LABEL = 4096


def names(flags):
    return [reason.name for reason in Reason if int(flags) & int(reason)]


def lookup(data, dotted):
    value = data
    for name in dotted.split("."):
        if not isinstance(value, dict) or name not in value:
            return None
        value = value[name]
    return value


def reference_schedule(evidence):
    evidence = Path(evidence).resolve(strict=True)
    for name, digest in (
        ("boundary_episode_summary.csv", BOUNDARIES),
        ("alignment_recipe.json", RECIPE),
        ("effective_model_data_config.json", EFFECTIVE),
        (f"{SCHEDULE_DIR}/motion_focus_manifest.json", MANIFEST),
        (f"{SCHEDULE_DIR}/sample_global_indices.npy", SCHEDULE),
    ):
        checked_file(contained(evidence, name), digest)
    from mibot.utils.doosan_motion_focus import MotionFocusPlan

    plan = MotionFocusPlan(evidence / SCHEDULE_DIR)
    if not plan.boundary_view or plan.indices.dtype != np.dtype("<i4") or len(plan.indices) != DRAWS:
        raise ValueError("Unexpected frozen schedule")
    return plan


def read_episode(root, record):
    path = contained(root, record["relative_episode"])
    if path != Path(root).resolve(strict=True) / record["relative_episode"]:
        raise ValueError(f"Episode path no longer matches allowlist: {path}")
    raw = path.read_bytes()
    if sha256(raw) != require_sha(record["episode_json_sha256"]):
        raise ValueError(f"Episode JSON identity mismatch: {path}")
    obj = json.loads(raw)
    if obj.get("num_frames") != record["num_frames"]:
        raise ValueError(f"Episode frame count mismatch: {path}")
    return obj


def verify_train_bytes(root, plan):
    root = Path(root).resolve(strict=True)
    if root.name != "train":
        raise ValueError("Expected the frozen train split root")
    for rec in plan.records.values():
        name = rec["relative_episode"]
        path = contained(root, name)
        if path != root / name:
            raise ValueError(f"Episode path no longer matches allowlist: {path}")
        checked_file(path, rec["episode_json_sha256"])


def episode_fields(obj):
    n = obj["num_frames"]
    arrays = []
    for key, shape in (
        ("proprios.joint_pos", (n, 6)), ("proprios.joint_vel", (n, 6)),
        ("proprios.tcp_pos", (n, 3)), ("proprios.tcp_rotvec", (n, 3)),
        ("proprios.gripper", (n,)), ("actions.semantic", (n, 7)),
    ):
        value = np.asarray(lookup(obj, key), dtype=np.float64)
        if key == "proprios.gripper" and value.shape == (n, 1):
            value = value[:, 0]
        if value.shape != shape:
            raise ValueError(f"Unexpected episode field shape: {key}: {value.shape}")
        arrays.append(value)
    return arrays


def positive_number(value):
    return type(value) in (float, int) and np.isfinite(value) and value > 0


def load_reviewed_policy(path, approved_sha):
    """The independently approved SHA is the trust root for reviewed evidence."""
    path = checked_file(path, approved_sha).resolve(strict=True)
    policy = json.loads(path.read_bytes())
    fixed = {
        "schema": VALIDITY_POLICY, "converter_commit": CONVERTER_COMMIT,
        "train_manifest_sha256": MANIFEST, "joint_order": list(JOINT_ORDER),
        "joint_unit": "rad", "joint_velocity_unit": "rad/s",
        "controller_alignment": "same_record_q_qdot_tcp_in_source_order",
        "nominal_period_seconds": NOMINAL_PERIOD,
    }
    if any(policy.get(k) != v for k, v in fixed.items()):
        raise ValueError("Missing or conflicting converter/controller provenance")
    sources = policy["provenance"]
    for purpose in ("converter", "controller_timing", "joint_continuity_policy", "tcp_residual_policy"):
        ref = sources[purpose]
        checked_file(contained(path.parent, ref["path"]), ref["sha256"])
    timing = policy["timing"]
    if timing["kind"] not in ("controller_per_frame_seconds", "verified_nominal_only"):
        raise ValueError("Unknown timestamp provenance")
    if timing["kind"] == "controller_per_frame_seconds":
        if not timing.get("timestamp_key") or not positive_number(timing.get("max_gap_seconds")):
            raise ValueError("Missing timestamp field or reviewed gap threshold")
        for purpose in ("timestamp_policy", "qdot_residual_policy"):
            ref = sources[purpose]
            checked_file(contained(path.parent, ref["path"]), ref["sha256"])
        if not positive_number(policy.get("qdot_residual_rad_s")):
            raise ValueError("Missing qdot residual threshold")
    for key in ("max_step_delta_rad", "tcp_label_xyz_residual_m", "tcp_label_rotation_residual_rad"):
        if not positive_number(policy.get(key)):
            raise ValueError(f"Missing positive reviewed diagnostic threshold: {key}")
    names_seen = set()
    for entry in policy.get("historical_findings", []):
        key = (entry["relative_episode"], entry["frame"])
        if key in names_seen or entry["classification"] not in ("tcp_label_only", "joint_issue"):
            raise ValueError("Invalid or duplicate historical finding")
        names_seen.add(key)
        if entry["basis"] not in ("independent_controller_record_alignment_review", "calibrated_fk_and_record_review",
                                   "converter_label_corruption_review"):
            raise ValueError("Historical finding requires evidence independent of qdot consistency")
        if not entry.get("reason"):
            raise ValueError("Missing historical finding reason")
        checked_file(contained(path.parent, entry["path"]), entry["sha256"])
    return policy


@dataclass(frozen=True)
class JointValidityPlan:
    observation: np.ndarray
    joint: np.ndarray
    gripper: np.ndarray
    reasons: np.ndarray
    segment: np.ndarray

    def slice(self, record):
        start = record["global_offset"]
        end = start + record["num_frames"]
        return JointValidityPlan(*(value[start:end] for value in vars(self).values()))

    @classmethod
    def load(cls, path, digest, *, rows=ORIGINAL):
        with np.load(checked_file(path, digest), allow_pickle=False) as data:
            if set(data.files) != set(cls.__annotations__):
                raise ValueError("Wrong validity arrays")
            values = [data[k] for k in cls.__annotations__]
        for array, dtype in zip(values, (bool, bool, bool, "<u2", "<i4"), strict=True):
            if array.shape != (rows,) or array.dtype != np.dtype(dtype):
                raise ValueError("Invalid validity array shape or dtype")
            array.setflags(write=False)
        return cls(*values)


def audit_episode(obj, record, policy):
    from mibot.utils.doosan_joint_metrics import rotvec_to_matrix, rotation_distance

    q, qdot, tcp, rotvec, gripper, labels = episode_fields(obj)
    n = len(q)
    q_ok = np.isfinite(q).all(axis=1)
    gripper_ok = np.isin(gripper, (0, 1))
    state_ok = (
        q_ok & gripper_ok & np.isfinite(qdot).all(axis=1)
        & np.isfinite(tcp).all(axis=1) & np.isfinite(rotvec).all(axis=1)
    )
    reasons = np.zeros(n, dtype="<u2")
    reasons[~state_ok] |= int(Reason.INVALID_ANCHOR_STATE)
    reasons[-1] |= int(Reason.TERMINAL)
    reasons[:-1][~(q_ok[:-1] & q_ok[1:])] |= int(Reason.INVALID_Q_ENDPOINT)
    with np.errstate(invalid="ignore", over="ignore"):
        dq = np.diff(q, axis=0)
        reasons[:-1][np.any(np.abs(dq) > policy["max_step_delta_rad"], axis=1)] |= int(Reason.JOINT_DISCONTINUITY_CANDIDATE)
    grip = np.zeros(n, dtype=bool)
    grip[:-1] = gripper_ok[1:] & (labels[:-1, 6] == gripper[1:])
    reasons[:-1][~grip[:-1]] |= int(Reason.GRIPPER_NEXT_STATE_MISMATCH)

    release = record["release_frame"]
    first, end = record["first_keep"], record["end_exclusive"]
    if (not gripper_ok.all() or gripper[0] != 0
            or np.flatnonzero(np.diff(gripper) != 0).tolist() != [release]
            or gripper[release + 1] != 1 or end != release + 2 or not first <= release):
        raise ValueError(f"Release/retained view mismatch: {record['relative_episode']}")
    if not np.isfinite(tcp[:first + 1]).all():
        raise ValueError(f"Cannot verify leading trim: {record['relative_episode']}")
    leading = np.flatnonzero(np.linalg.norm(tcp[:first + 1] - tcp[0], axis=1) >= 0.0004)
    if leading.tolist() != [first]:
        raise ValueError(f"Leading trim rule mismatch: {record['relative_episode']}")
    if not grip[release]:
        # Preserve evidence and mask the inconsistent gripper target.
        release_target = "mismatch"
    else:
        release_target = "verified"

    timing = policy["timing"]
    ts = None
    residual = None
    interval = None
    timing_bad = np.zeros(n - 1, dtype=bool)
    candidates = {}
    for key in ("time", "timestamp", "timestamps", "proprios.timestamp", "proprios.timestamps",
                timing.get("timestamp_key")):
        if key and key not in candidates:
            value = lookup(obj, key)
            if value is not None:
                candidates[key] = {"type": type(value).__name__, "shape": list(np.shape(value))}
    if timing["kind"] == "controller_per_frame_seconds":
        ts = np.asarray(lookup(obj, timing["timestamp_key"]), dtype=np.float64)
        if ts.shape != (n,):
            raise ValueError("Missing qualified per-frame controller timestamps")
        interval = np.diff(ts)
        timing_bad |= ~np.isfinite(interval) | (interval <= 0) | (interval > timing["max_gap_seconds"])
    elif any(item["shape"] in ([n], [n, 1]) for item in candidates.values()):
        raise ValueError("Per-frame timestamp candidate requires provenance review")
    if timing.get("controller_record_index_key"):
        index = np.asarray(lookup(obj, timing["controller_record_index_key"]), dtype=np.float64)
        if index.shape != (n,) or not np.isfinite(index).all() or np.any(index != np.floor(index)):
            raise ValueError("Missing/malformed controller record IDs")
        expected = timing.get("controller_record_index_stride")
        if type(expected) is not int or expected < 1:
            raise ValueError("Missing reviewed controller record index stride")
        timing_bad |= np.diff(index) != expected
    reasons[:-1][timing_bad] |= int(Reason.TIMESTAMP_OR_RECORD_DISCONTINUITY)
    if ts is not None:
        residual = np.full((n - 1, 6), np.nan)
        with np.errstate(invalid="ignore", over="ignore"):
            residual[~timing_bad] = (dq[~timing_bad] / interval[~timing_bad, None]
                                     - 0.5 * (qdot[:-1][~timing_bad] + qdot[1:][~timing_bad]))
        reasons[:-1][np.any(np.abs(residual) > policy["qdot_residual_rad_s"], axis=1)] |= int(Reason.QDOT_RESIDUAL_CANDIDATE)

    findings = {(v["relative_episode"], v["frame"]): v for v in policy.get("historical_findings", [])}
    anomalies = []
    blocking = (Reason.INVALID_Q_ENDPOINT | Reason.JOINT_DISCONTINUITY_CANDIDATE
                | Reason.TIMESTAMP_OR_RECORD_DISCONTINUITY | Reason.QDOT_RESIDUAL_CANDIDATE)
    for frame in record["invalid_action_indices"]:
        if frame == n - 1:
            continue
        off = record["global_offset"]
        evidence = findings.get((record["relative_episode"], frame))
        measured_xyz = tcp[frame + 1] - tcp[frame]
        xyz_residual = labels[frame, :3] - measured_xyz
        measured_rot = rotation_error = None
        if np.isfinite(rotvec[frame:frame + 2]).all():
            measured_rot = rotvec_to_matrix(rotvec[frame + 1]) @ rotvec_to_matrix(rotvec[frame]).T
            if np.isfinite(labels[frame, 3:6]).all():
                rotation_error = float(rotation_distance(rotvec_to_matrix(labels[frame, 3:6]), measured_rot))
        tcp_disagrees = (np.linalg.norm(xyz_residual) > policy["tcp_label_xyz_residual_m"]
                         or (rotation_error is not None and rotation_error > policy["tcp_label_rotation_residual_rad"]))
        if evidence and evidence["classification"] == "joint_issue":
            classification = "confirmed_joint_issue"
            decision = "independent_review_identified_joint_issue"
            reasons[frame] |= int(Reason.CONFIRMED_HISTORICAL_JOINT_ISSUE)
        elif (evidence and evidence["classification"] == "tcp_label_only" and tcp_disagrees
              and state_ok[frame:frame + 2].all() and not int(reasons[frame]) & int(blocking)):
            classification = "confirmed_tcp_label_only"
            decision = "independent_review_and_adjacent_tcp_label_residual"
        else:
            classification = "unresolved"
            decision = ("independent_review_absent" if evidence is None else
                        "independent_review_conflicts_with_adjacent_checks")
            reasons[frame] |= int(Reason.UNRESOLVED_HISTORICAL_ANOMALY)
        segment_start, segment_end = max(0, frame - 1), min(n, frame + 3)
        anomalies.append({
            "episode": record["relative_episode"], "episode_json_sha256": record["episode_json_sha256"],
            "frame": frame, "global_index": off + frame,
            "original_invalid_action_indices": record["invalid_action_indices"],
            "original_episode_max_pose_label_mismatch_mm": record["max_pose_label_mismatch_mm"],
            "label_xyz_m": json_array(labels[frame, :3]), "label_spatial_rotvec_rad": json_array(labels[frame, 3:6]),
            "measured_xyz_m": json_array(measured_xyz), "xyz_residual_m": json_array(xyz_residual),
            "measured_spatial_rotation_matrix": json_array(measured_rot),
            "rotation_residual_rad": rotation_error, "context_first_frame": segment_start,
            "q_rad": json_array(q[segment_start:segment_end]), "qdot_rad_s": json_array(qdot[segment_start:segment_end]),
            "timestamps_s": None if ts is None else json_array(ts[segment_start:segment_end]),
            "qdot_residual_rad_s": None if residual is None else json_array(residual[segment_start:segment_end-1]),
            "timing_diagnostics": timing["kind"], "q_finite": q_ok[frame:frame + 2].tolist(),
            "units_provenance": "reviewed_converter_and_controller_contract",
            "wrap_candidate_test": "reviewed_magnitude_threshold_on_raw_delta_without_wrapping",
            "release_frame": release, "retained_terminal": end - 1, "original_terminal": n - 1,
            "classification": classification, "review_evidence": evidence, "decision_reason": decision,
            "reason_codes": names(reasons[frame]),
        })

    blocking |= Reason.UNRESOLVED_HISTORICAL_ANOMALY | Reason.CONFIRMED_HISTORICAL_JOINT_ISSUE | Reason.TERMINAL
    joint = (reasons & int(blocking)) == 0
    segment = np.r_[0, np.cumsum(~joint[:-1])].astype("<i4")
    for anomaly in anomalies:
        frame = anomaly["frame"]
        anomaly["transition_joint_mask"] = [bool(joint[frame])] * 6
        anomaly["segment_before_after"] = segment[frame:frame + 2].tolist()
        anomaly["anchor_observation_valid"] = bool(state_ok[frame])
    timing_report = {
        "kind": timing["kind"], "nominal_period_seconds": policy["nominal_period_seconds"],
        "timestamp_fields_seen": candidates, "timing_or_record_flag_count": int(timing_bad.sum()),
        "timing_flag_frames": np.flatnonzero(timing_bad).tolist(),
        "controller_record_index_key": timing.get("controller_record_index_key"),
        "duplicate_timestamp_count": None if interval is None else int((interval == 0).sum()),
        "nonmonotone_timestamp_count": None if interval is None else int((interval < 0).sum()),
        "gap_count": None if interval is None else int((interval > timing["max_gap_seconds"]).sum()),
        "interval_seconds": distribution(interval), "qdot_residual_rad_s": distribution(residual),
        "invalid_observation_frames": np.flatnonzero(~state_ok).tolist(),
        "joint_discontinuity_frames": np.flatnonzero(reasons & int(Reason.JOINT_DISCONTINUITY_CANDIDATE)).tolist(),
        "qdot_residual_flag_frames": np.flatnonzero(reasons & int(Reason.QDOT_RESIDUAL_CANDIDATE)).tolist(),
        "release_target": release_target, "gripper_mismatch_frames": np.flatnonzero(~grip[:-1]).tolist(),
        "terminal_semantic": json_array(labels[-1]),
    }
    return JointValidityPlan(state_ok, joint, grip, reasons, segment), anomalies, timing_report


def distribution(value):
    if value is None:
        return None
    value = np.asarray(value)
    finite = value[np.isfinite(value)]
    return {"count": int(finite.size), "nonfinite": int(value.size - finite.size),
            "quantiles_0_01_50_99_100": np.quantile(finite, [0, .01, .5, .99, 1]).tolist()
            if finite.size else None}


def json_array(value):
    if value is None:
        return None
    array = np.asarray(value)
    return np.where(np.isfinite(array), array, None).tolist()


def scheduled_coverage(plan, validity, anomalies):
    rows = list(plan.records.values())
    offsets = np.array([r["global_offset"] for r in rows] + [len(validity.joint)])
    draws = plan.indices
    if np.any((draws < 0) | (draws >= offsets[-1])):
        raise ValueError("Schedule index outside episode table")
    episode = np.searchsorted(offsets, draws, side="right") - 1
    local = draws - offsets[episode]
    lo = np.array([r["first_keep"] for r in rows])[episode]
    end = np.array([r["end_exclusive"] for r in rows])[episode] - 1
    if np.any((local < lo) | (local >= end)):
        raise ValueError("Schedule violates original retained boundaries")
    available = validity.observation[draws] & validity.joint[draws]
    natural = sum(r["end_exclusive"] - 1 - r["first_keep"] for r in rows)
    first_bad = np.minimum.accumulate(np.where(~validity.joint, np.arange(offsets[-1]), offsets[-1])[::-1])[::-1]
    retained_length = np.minimum(end - local, 30)
    actual_length = np.where(validity.observation[draws], np.minimum(retained_length, first_bad[draws] - draws), 0)
    if not np.array_equal(available, actual_length > 0):
        raise ValueError("Joint schedule mask accounting changed")
    anomaly_bounds = [(a, plan.records[a["episode"]]) for a in anomalies]
    affected = np.zeros(len(draws), dtype=bool)
    changed_historical = np.zeros(len(draws), dtype=bool)
    anchor = np.zeros(len(draws), dtype=bool)
    for anomaly, r in anomaly_bounds:
        frame, index = anomaly["frame"], anomaly["global_index"]
        if not r["first_keep"] <= frame < r["end_exclusive"] - 1:
            raise ValueError("Historical anomaly falls outside frozen retained transitions")
        includes = (draws >= r["global_offset"] + max(r["first_keep"], frame - 29)) & (draws <= index)
        starts = draws == index
        affected |= includes
        anchor |= starts
        changed = includes & (actual_length <= index - draws)
        changed_historical |= changed
        anomaly.update(anchor_draws=int(starts.sum()), affected_draws=int(includes.sum()),
                       affected_distinct_anchors=int(np.unique(draws[includes]).size),
                       draws_without_joint_supervision_at_transition=int(changed.sum()),
                       unusable_anchor_draws=int((starts & ~available).sum()))
    failures = []
    for position in np.flatnonzero(~available):
        r, g = rows[episode[position]], draws[position]
        failures.append({"schedule_position": int(position), "global_index": int(g),
                         "episode": r["relative_episode"], "frame": int(local[position]),
                         "reason_codes": names(validity.reasons[g])})
    return {
        "natural_candidates": natural, "draws": len(draws), "unique_scheduled_anchors": int(np.unique(draws).size),
        "historical_anchor_draws": int(anchor.sum()), "historical_affected_draws": int(affected.sum()),
        "historical_distinct_affected_anchors": int(np.unique(draws[affected]).size),
        "historical_draws_without_joint_supervision_at_anomaly": int(changed_historical.sum()),
        "usable_draws": int(available.sum()), "unusable_draws": len(failures), "failures": failures,
        "retained_target_length_histogram": np.bincount(retained_length, minlength=31).tolist(),
        "joint_valid_length_histogram": np.bincount(actual_length, minlength=31).tolist(),
    }
