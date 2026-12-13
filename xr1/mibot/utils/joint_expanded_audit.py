"""Train-only joint continuity, terminal convention and normalization for the untrimmed view."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mibot.utils.doosan_action_contract import ACTION_EPS, array_f32, array_sha, write_json
from mibot.utils.doosan_joint_action import PopulationMoments, build_observation_relative_targets
from mibot.utils.doosan_joint_metrics import rotation_distance, rotvec_to_matrix
from mibot.utils.doosan_joint_validity import (
    JointValidityPlan, NOMINAL_PERIOD, Reason, distribution, episode_fields, json_array, names, read_episode,
)

CAMERA_ORDER = ("external_camera_2", "tcp_camera")
BATCH_ANCHORS = 512


def source_indices(obj):
    n = obj["num_frames"]
    meta = obj["xr1_export"]
    if (meta["schema_version"] != "doosan_xr1_exchange_v1"
            or meta["state_source_field"] != "observation_state_25d"
            or meta["action_source_field"] != "action_7d"
            or meta["action_transform"] != "identity_pass_through"
            or tuple(meta["camera_order"]) != CAMERA_ORDER):
        raise ValueError("Unexpected original XR-1 export metadata")
    indices = tuple(meta[key] for key in ("reference_indices", "action_target_reference_indices"))
    max_ref = np.iinfo(np.int64).max
    if any(not isinstance(v, list) or len(v) != n
           or any(type(i) is not int or not 0 <= i < max_ref for i in v) for v in indices):
        raise ValueError("Invalid source reference indices")
    return tuple(np.asarray(v, dtype="<i8") for v in indices)


def audit_episode(obj, record, policy=None, *, diagnostics=True, adjacent_diagnostics=None):
    q, qdot, tcp, rv, grip, labels = episode_fields(obj)
    n = len(q)
    ref, target = source_indices(obj)
    q_finite = np.isfinite(q).all(axis=1)
    g_binary = np.isin(grip, (0, 1))
    state = q_finite & g_binary & np.isfinite(np.concatenate([qdot, tcp, rv], axis=1)).all(axis=1)
    reasons = np.zeros(n, dtype="<u2")
    reasons[~state] |= int(Reason.INVALID_ANCHOR_STATE)
    reasons[-1] |= int(Reason.TERMINAL)
    reasons[:-1][~(q_finite[:-1] & q_finite[1:])] |= int(Reason.INVALID_Q_ENDPOINT)
    ref_gap = np.diff(ref) != 1
    next_source = target == ref + 1
    record_gap = ref_gap | ~next_source[:-1]
    findings = {(v["relative_episode"], v["frame"]): v for v in (policy or {}).get("historical_findings", [])}
    reasons[:-1][record_gap] |= int(Reason.TIMESTAMP_OR_RECORD_DISCONTINUITY)
    reasons[:-1][ref_gap] |= int(Reason.EXPORTED_REFERENCE_GAP)
    reasons[~next_source] |= int(Reason.NONADJACENT_ACTION_TARGET)
    timestamp_candidates = [key for table in (obj, obj["proprios"])
                            for key, value in table.items() if key.lower() in ("time", "timestamp", "timestamps")
                            and isinstance(value, list) and len(value) == n]
    with np.errstate(over="ignore", invalid="ignore"):
        d_q = np.diff(q, axis=0)
    reasons[:-1][~np.isfinite(d_q).all(axis=1)] |= int(Reason.INVALID_Q_ENDPOINT)
    if policy and policy.get("continuity"):
        limit = np.asarray(policy["continuity"]["max_step_delta_rad"])
        reasons[:-1][np.any(np.abs(d_q) > limit, axis=1)] |= int(Reason.JOINT_DISCONTINUITY_CANDIDATE)
    label_binary = np.isin(labels[:, 6], (0, 1))
    reasons[~label_binary] |= int(Reason.INVALID_ORIGINAL_GRIPPER_LABEL)
    # Cross-check a label against the next exported observation only when
    # that observation actually supplies the declared next-source target.
    target_visible = ~ref_gap & next_source[:-1]
    target_match = g_binary[1:] & (labels[:-1, 6] == grip[1:])
    reasons[:-1][target_visible & ~target_match] |= int(Reason.GRIPPER_NEXT_STATE_MISMATCH)
    source_label_reviewed = bool(policy and policy["terminal_gripper"] == "next_source_record_binary")
    if policy and not source_label_reviewed:
        raise ValueError("Original terminal gripper convention requires next-source review")
    grip_valid = next_source & label_binary
    grip_valid[:-1] &= np.where(target_visible, target_match, source_label_reviewed)
    grip_valid[-1] &= source_label_reviewed
    anomalies = []
    motion_block = (Reason.INVALID_Q_ENDPOINT | Reason.TIMESTAMP_OR_RECORD_DISCONTINUITY
                    | Reason.JOINT_DISCONTINUITY_CANDIDATE | Reason.TERMINAL
                    | Reason.CONFIRMED_HISTORICAL_JOINT_ISSUE | Reason.UNRESOLVED_HISTORICAL_ANOMALY)
    with np.errstate(over="ignore", invalid="ignore"):
        residual = d_q / NOMINAL_PERIOD - 0.5 * (qdot[:-1] + qdot[1:]) if diagnostics else None
    if diagnostics:
        residual[ref_gap] = np.nan
    for frame in record.get("invalid_action_indices", ()):
        if frame == n - 1:
            continue
        evidence = findings.get((record["relative_episode"], frame))
        classification, decision = "unresolved", "no independently reviewed evidence for joint continuity"
        if evidence and evidence["classification"] == "joint_issue":
            classification, decision = "joint_issue", "independent record review"
            reasons[frame] |= int(Reason.CONFIRMED_HISTORICAL_JOINT_ISSUE)
        elif (evidence and evidence["classification"] == "tcp_label_only"
              and state[frame:frame + 2].all() and not reasons[frame] & int(motion_block)):
            classification, decision = "cartesian_label_only", "independent label and aligned-record review"
        elif record_gap[frame]:
            classification = "source_index_discontinuity"
            decision = "structural reference gap prevents joint supervision; TCP label corruption is unestablished"
        else:
            reasons[frame] |= int(Reason.UNRESOLVED_HISTORICAL_ANOMALY)
        if not diagnostics:
            continue
        lo, hi = max(0, frame - 1), min(n, frame + 3)
        measured = tcp[frame + 1] - tcp[frame]
        rotation = None
        if np.isfinite(np.r_[rv[frame:frame+2].ravel(), labels[frame, 3:6]]).all():
            measured_rotation = rotvec_to_matrix(rv[frame + 1]) @ rotvec_to_matrix(rv[frame]).T
            rotation = float(rotation_distance(rotvec_to_matrix(labels[frame, 3:6]), measured_rotation))
        anomalies.append(dict(
            episode=record["relative_episode"], episode_json_sha256=record.get("episode_json_sha256"),
            frame=frame, global_index=record["global_offset"] + frame,
            classification=classification, decision=decision, review_evidence=evidence,
            original_invalid_action_indices=record["invalid_action_indices"],
            original_episode_max_pose_label_mismatch_mm=record["max_pose_label_mismatch_mm"],
            context_first_frame=lo, q_rad=json_array(q[lo:hi]), qdot_rad_s=json_array(qdot[lo:hi]),
            adjacent_q_delta_rad=json_array(d_q[frame]), observed_tcp_xyz_m=json_array(tcp[lo:hi]),
            observed_tcp_rotvec_rad=json_array(rv[lo:hi]), original_semantic_labels=json_array(labels[lo:hi]),
            cartesian_translation_residual_m=json_array(labels[frame, :3] - measured),
            cartesian_rotation_residual_rad=rotation, reference_indices=ref[lo:hi].tolist(),
            target_reference_indices=target[lo:hi].tolist(),
            nominal_qdot_residual_rad_s=json_array(residual[lo:hi-1]),
            source_processed_episode=obj["xr1_export"]["source_processed_episode"],
            gripper_valid=bool(grip_valid[frame]), reasons=names(reasons[frame]),
            transition_joint_valid=not bool(reasons[frame] & int(motion_block)),
        ))
    joint = (reasons & int(motion_block)) == 0
    segment = np.r_[0, np.cumsum(~joint[:-1])].astype("<i4")
    validity = JointValidityPlan(state, joint, grip_valid, reasons, segment)
    if not diagnostics:
        return validity, [], {}
    if adjacent_diagnostics is not None:
        adjacent_diagnostics.append((d_q[~ref_gap], qdot, residual[~ref_gap]))
    releases = np.flatnonzero(g_binary[:-1] & g_binary[1:] & (grip[:-1] == 0) & (grip[1:] == 1))
    moving = np.flatnonzero(np.any(d_q != 0, axis=1))
    return validity, anomalies, dict(
        episode=record["relative_episode"], frames=n, shapes={
            "joint_pos": list(np.shape(obj["proprios"]["joint_pos"])),
            "joint_vel": list(np.shape(obj["proprios"]["joint_vel"])),
            "tcp_pos": list(np.shape(obj["proprios"]["tcp_pos"])),
            "tcp_rotvec": list(np.shape(obj["proprios"]["tcp_rotvec"])),
            "gripper": list(np.shape(obj["proprios"]["gripper"])),
            "semantic": list(labels.shape),
        },
        initial_exact_stationary_transitions=int(moving[0]) if len(moving) else n - 1,
        exact_stationary_transitions=int(np.all(d_q == 0, axis=1).sum()),
        original_tcp_zero_motion_transitions=int(np.all(labels[:-1, :6] == 0, axis=1).sum()),
        valid_joint_transitions=int(joint.sum()), valid_gripper_transitions=int(grip_valid.sum()),
        invalid_observation_frames=np.flatnonzero(~state).tolist(),
        invalid_nonterminal_gripper_frames=np.flatnonzero(~grip_valid[:-1]).tolist(),
        next_source_index_pairs=int(next_source.sum()),
        nonadjacent_action_target_frames=np.flatnonzero(~next_source).tolist(),
        reference_pairs_sha256=hashlib.sha256(np.column_stack((ref, target)).astype("<i8").tobytes()).hexdigest(),
        first_source_reference=int(ref[0]),
        binary_gripper_observation_rows=int(g_binary.sum()),
        binary_original_gripper_labels=int(label_binary.sum()),
        gripper_visible_target_rows=int(target_visible.sum()),
        gripper_visible_target_matches=int((target_visible & target_match).sum()),
        source_only_gripper_labels=int((grip_valid[:-1] & ~target_visible).sum()) + int(grip_valid[-1]),
        original_release_label_rows=np.flatnonzero((grip == 0) & (labels[:, 6] == 1)).tolist(),
        original_release_source_row=record.get("release_frame"),
        measured_release_source_rows=releases.tolist(),
        post_release_observation_rows=int(n - int(releases[0]) - 2) if len(releases) else None,
        terminal_gripper_valid=bool(grip_valid[-1]), terminal_gripper_label=json_array(labels[-1, 6]),
        terminal_gripper_observation=json_array(grip[-1]),
        terminal_source_reference=int(ref[-1]), terminal_label_source_reference=int(target[-1]),
        source_index_discontinuities=[dict(frame=int(i), source_indices=ref[i:i+2].tolist(),
                                           target_index=int(target[i]), invalidated=True,
                                           target_visible=bool(target_visible[i]),
                                           gripper_observations=json_array(grip[i:i+2]),
                                           gripper_label=json_array(labels[i, 6]),
                                           gripper_label_eligible=bool(grip_valid[i]),
                                           q_rad=json_array(q[i:i+2]),
                                           qdot_rad_s=json_array(qdot[i:i+2])) for i in np.flatnonzero(record_gap)],
        continuity_threshold_rad=(policy or {}).get("continuity"),
        continuity_threshold_flags=np.flatnonzero(reasons & int(Reason.JOINT_DISCONTINUITY_CANDIDATE)).tolist(),
        q_rad_per_joint=[distribution(q[:, j]) for j in range(6)],
        adjacent_abs_dq_rad_per_joint=[distribution(np.abs(d_q[~ref_gap, j])) for j in range(6)],
        measured_qdot_rad_s_per_joint=[distribution(qdot[:, j]) for j in range(6)],
        adjacent_nominal_qdot_residual_rad_s_per_joint=[distribution(residual[~ref_gap, j]) for j in range(6)],
        timestamp_field_type=type(obj.get("time")).__name__, timestamp_candidates=timestamp_candidates,
    )


def scan_train(train, records, policy):
    train = Path(train).resolve(strict=True)
    if train.name != "train":
        raise ValueError("Joint qualification accepts the frozen train split only")
    actual_paths = sorted(p.relative_to(train).as_posix() for p in train.rglob("*.json"))
    if actual_paths != list(records):
        raise ValueError("Train file inventory differs from the original schedule")
    values, anomalies, reports, media, inventory, found, adjacent = [], [], [], {}, [], set(), []
    for name, row in records.items():
        episode = read_episode(train, row)
        actual, anomaly, report = audit_episode(episode, row, policy, adjacent_diagnostics=adjacent)
        values.append(actual)
        anomalies.extend(anomaly)
        reports.append(report)
        found.update((a["episode"], a["frame"]) for a in anomaly)
        sources = []
        if set(episode["videos"]) != set(CAMERA_ORDER):
            raise ValueError(f"Unexpected cameras: {name}")
        for camera in CAMERA_ORDER:
            info, = episode["videos"][camera]
            key = info["path"]
            if key in media:
                raise ValueError(f"Repeated train source media: {key}")
            media[key] = (camera, int(info["start"]), row["num_frames"], info.get("crop_bbox"))
            sources.append(key)
        expected = ["videos." + camera for camera in CAMERA_ORDER]
        if any(prompt["images"] != expected for prompt in episode["instruction"]["general"]):
            raise ValueError(f"Unexpected camera order: {name}")
        inventory.append(dict(episode=name, frames=row["num_frames"], sha256=row["episode_json_sha256"],
                              sources=sorted(sources)))
    if any((v["relative_episode"], v["frame"]) not in found for v in (policy or {}).get("historical_findings", [])):
        raise ValueError("A reviewed anomaly does not refer to an original nonterminal anomaly")
    validity = JointValidityPlan(*(np.concatenate([getattr(v, name) for v in values])
                                  for name in JointValidityPlan.__annotations__))
    distributions = {}
    for name, arrays in zip(("reference_adjacent_dq_rad", "exported_observation_qdot_rad_s",
                             "reference_adjacent_nominal_qdot_residual_rad_s"), zip(*adjacent), strict=True):
        merged = np.concatenate(arrays)
        distributions[name] = [distribution(merged[:, j]) for j in range(6)]
    return validity, anomalies, reports, media, inventory, distributions


def compute_statistics(train, plan, validity, state, output, *, converter_qualified=True):
    """Exact quantiles from bounded disk scratch and batch-sized float64 moments."""
    eligible_count = int((validity.observation & validity.joint).sum())
    if not eligible_count:
        raise ValueError("No naturally eligible nonterminal training anchors")
    moment = PopulationMoments()
    cursor = 0
    terminal_supervision = np.zeros(30, dtype=np.int64)
    with TemporaryDirectory(prefix="moments-", dir=output) as scratch:
        path = Path(scratch) / "valid-cell-values.f64"
        values = np.memmap(path, dtype="<f8", mode="w+", shape=(30, 7, eligible_count))
        for record in plan.records.values():
            episode = read_episode(train, record)
            q, _, _, _, _, labels = episode_fields(episode)
            v = validity.slice(record)
            terminal = record["num_frames"] - 1
            anchors = np.flatnonzero(v.observation & v.joint)
            for start in range(0, len(anchors), BATCH_ANCHORS):
                rows = anchors[start:start + BATCH_ANCHORS]
                raw, mask = build_observation_relative_targets(
                    q, labels[:, 6], rows, v.observation, v.joint, v.gripper, terminal,
                    terminal_gripper=True, gripper_breaks=(v.reasons & int(Reason.EXPORTED_REFERENCE_GAP)) != 0,
                )
                x, m = raw[..., :7], mask[..., :7]
                moment.update(x, m)
                terminal_supervision += ((rows[:, None] + np.arange(30) == terminal) & m[..., 6]).sum(axis=0)
                end = cursor + len(rows)
                values[:, :, cursor:end] = np.where(m, x, np.nan).transpose(1, 2, 0)
                cursor = end
        if cursor != eligible_count:
            raise ValueError("Natural statistics anchor accounting differs")
        mean = np.zeros((30, 60), dtype="<f4")
        std = np.zeros_like(mean)
        mean[:, :7] = moment.mean
        std[:, :7] = np.sqrt(moment.m2 / np.maximum(moment.count, 1))
        cells, issues = [], []
        for row, ch in np.ndindex(30, 7):
            x = np.asarray(values[row, ch])
            x = x[np.isfinite(x)]
            n = len(x)
            center, scale = mean[row, ch], std[row, ch]
            with np.errstate(over="ignore", invalid="ignore"):
                normalized = ((x - center) / (scale + ACTION_EPS)).astype("<f4")
            raw_dist, normalized_dist = distribution(x), distribution(normalized)
            degenerate = (n > 0 and x.min() == x.max())
            flagged = []
            if n == 0:
                flagged.append("zero_supervised_count")
            if n != moment.count[row, ch] or not np.isfinite([center, scale]).all() or not np.isfinite(normalized).all():
                flagged.append("nonfinite_or_count_mismatch")
            if n and not degenerate and scale == 0:
                flagged.append("nonconstant_scale_underflow")
            if flagged:
                issues.append(dict(row=row, channel=ch, reasons=flagged))
            if n:
                q1, q3 = np.quantile(x, [.25, .75])
                iqr = q3 - q1
                outer = int(((x < q1 - 3 * iqr) | (x > q3 + 3 * iqr)).sum()) if iqr else None
            else:
                outer = None
            cells.append(dict(row=row, channel=ch, count=n, distribution=raw_dist,
                              normalized_distribution=normalized_dist, outside_three_iqr_count=outer,
                              mean_f64=float(moment.mean[row, ch]),
                              std_f64=float(np.sqrt(moment.m2[row, ch] / max(1, n))),
                              near_zero_scale=bool(scale <= ACTION_EPS), constant=bool(degenerate),
                              stored_f32_mean=float(center) if np.isfinite(center) else None,
                              stored_f32_std=float(scale) if np.isfinite(scale) else None))
        del values
    stats = dict(status="QUALIFIED_POPULATION" if converter_qualified else "PROVISIONAL_WITHOUT_SOURCE_ONLY_GRIPPER",
                 population="each_untrimmed_natural_eligible_anchor_once", anchors=eligible_count,
                 mask="verified_joint_path_and_independent_gripper", quantiles="exact_numpy_per_cell_float64",
                 gripper_provenance=("source_reviewed_original_next_source_binary_labels_on_anchor_reference_grid"
                                     if converter_qualified else "visible_next_source_binary_match_only"),
                 original_gripper_population_equivalence="unestablished",
                 epsilon=ACTION_EPS, near_zero_definition="saved_std_at_or_below_action_epsilon",
                 terminal_gripper_supervision_per_horizon=terminal_supervision.tolist(),
                 cells=cells, issues=issues, normalization_sha256={})
    if not issues:
        for key, array in dict(mean=mean, std=std, **state).items():
            array = array_f32(array)
            if converter_qualified:
                np.save(output / f"{key}.npy", array, allow_pickle=False)
            stats["normalization_sha256"][key] = array_sha(array)
    write_json(output / "statistics.json", stats)
    return stats
