#!/usr/bin/env python3
"""Offline provenance, allowlisted training audit, normalization and CPU gates."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from mibot.utils.doosan_action_contract import (
    ACTION_EPS, BASE_COMMIT, BOUNDARIES, EFFECTIVE, JOINT, MANIFEST, PARENT_COMMIT,
    RECIPE, SCHEDULE, SOURCE_ARCHIVE, STATE_HASHES, array_f32, array_sha, canonical_json,
    checked_file, contained, file_sha, sha256, write_json,
)
from mibot.utils.doosan_joint_action import PopulationMoments, build_observation_relative_targets
from mibot.utils.doosan_joint_artifacts import (
    AUDIT, SCHEDULE_RECEIPT, STATS, REPO, git, read_audit, read_schedule, read_stats, source_manifest,
)
from mibot.utils.doosan_joint_validity import (
    DRAWS, NATURAL, ORIGINAL, JointValidityPlan, Reason, audit_episode, episode_fields, load_reviewed_policy,
    read_episode, reference_schedule, scheduled_coverage,
)

EVIDENCE_INDEX = "d84616b39577c9de5e20d41c0447a8466283a17d95edf27ffb6a4124ddbd3337"
OLD_ANOMALIES = "xr1/experiments/motion_focus_v1/motion_focus_manifest.json"
POPULATION = "natural-retained-eligible"
QUANTILES = [0, .001, .01, .5, .99, .999, 1]


def digest_entries(path):
    entries = {}
    for line in path.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name in entries:
            raise ValueError("Duplicate SHA256 entry")
        entries[name] = digest
    return entries


def verify_source(base_commit, evidence):
    evidence = Path(evidence).resolve(strict=True)
    if base_commit != BASE_COMMIT or git("rev-parse", f"{base_commit}^").decode().strip() != PARENT_COMMIT:
        raise ValueError("Incorrect immutable starting commit or parent")
    checks = digest_entries(checked_file(evidence / "SHA256SUMS", EVIDENCE_INDEX))
    if len(checks) != 32:
        raise ValueError("Incorrect archived evidence count")
    for name, digest in checks.items():
        checked_file(contained(evidence, name), digest)
    source = digest_entries(checked_file(evidence / "source_sha256.txt", SOURCE_ARCHIVE))
    if len(source) != 15:
        raise ValueError("Incorrect archived source count")
    for name, digest in source.items():
        checked_file(contained(evidence, f"source_snapshot/{name}"), digest)
        if sha256(git("show", f"{base_commit}:{name}")) != digest:
            raise ValueError(f"Baseline Git blob mismatch: {name}")
    plan = reference_schedule(evidence)
    records, historical = validate_frozen_records(evidence, plan)
    retained = np.zeros(ORIGINAL, dtype=bool)
    affected = retained.copy()
    anchors = retained.copy()
    offset = 0
    for row in records:
        lo, end, size = row["first_keep"], row["end_exclusive"], row["num_frames"]
        if row["global_offset"] != offset or not 0 <= lo < end - 1 < size:
            raise ValueError("Frozen episode enumeration/trim mismatch")
        retained[offset + lo:offset + end - 1] = True
        offset += size
    for episode, frame in historical:
        row = plan.records[episode]
        offset = row["global_offset"]
        if not row["first_keep"] <= frame < row["end_exclusive"] - 1:
            raise ValueError("Historical anomaly falls outside frozen retained transitions")
        anchors[offset + frame] = True
        affected[offset + max(row["first_keep"], frame - 29):offset + frame + 1] = True
    draws = plan.indices
    if draws.min() < 0 or draws.max() >= ORIGINAL or not retained[draws].all():
        raise ValueError("Invalid frozen scheduled draw")
    counts = (int(retained.sum()), np.unique(draws).size, int(anchors[draws].sum()),
              int(affected[draws].sum()), np.unique(draws[affected[draws]]).size)
    if counts != (NATURAL, 271925, 71, 2630, 752):
        raise ValueError("Named archive has unexpected frozen populations")
    print("VERIFY_SOURCE=PASS evidence_files=32 archived_git_blobs=15 "
          "nominal_anchors=275327 frozen_draws=1158816 historical_anchor_draws=71 "
          "historical_affected_draws=2630")


def validate_frozen_records(evidence, plan):
    rows = list(plan.records.values())
    if len(rows) != 255:
        raise ValueError("Expected the frozen 255-episode train view")
    old = json.loads(git("show", f"{BASE_COMMIT}:{OLD_ANOMALIES}"))
    def anomaly_rows(records):
        return {(r["relative_episode"], f): (r["global_offset"], r["num_frames"], r["max_pose_label_mismatch_mm"])
                for r in records for f in r["invalid_action_indices"] if f != r["num_frames"] - 1}
    historical = anomaly_rows(old["train_episode_records"])
    if len(historical) != 27 or len({name for name, _ in historical}) != 20 or historical != anomaly_rows(rows):
        raise ValueError("Historical anomaly identity mismatch")
    with (evidence / "boundary_episode_summary.csv").open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    if len(csv_rows) != len(rows):
        raise ValueError("Boundary record inventory mismatch")
    for row, csv_row in zip(rows, csv_rows, strict=True):
        name = row["relative_episode"]
        if (csv_row["relative_episode"] != name or
            any(int(csv_row[k]) != row[k] for k in ("first_keep", "end_exclusive", "release_frame"))
            or int(csv_row["frames"]) != row["num_frames"]
            or int(csv_row["full_open_frame"]) != row["end_exclusive"] - 1
            or row["release_frame"] != row["end_exclusive"] - 2
            or int(csv_row["retained_sample_anchors"]) != row["end_exclusive"] - row["first_keep"] - 1):
            raise ValueError(f"Boundary disagreement: {name}")
    return rows, historical


def validate_boundaries(train, evidence, plan):
    if train.name != "train":
        raise ValueError("Expected the frozen train split root")
    rows, historical = validate_frozen_records(evidence, plan)
    paths = []
    for row in rows:
        name = row["relative_episode"]
        path = contained(train, name)
        if path != train / name or path.suffix != ".json":
            raise ValueError(f"Altered allowlist path: {name}")
        paths.append(path)
    if len(set(paths)) != 255:
        raise ValueError("Duplicate train paths")
    plan.sampling_indices(paths, [r["num_frames"] for r in rows], train, DRAWS)
    return rows, historical


def audit_train(train_root, evidence, output, policy_path, policy_sha):
    train = Path(train_root).resolve(strict=True)
    evidence = Path(evidence).resolve(strict=True)
    output = Path(output).resolve()
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in (train, evidence)):
        raise ValueError("Audit output must be separate from input roots")
    verify_source(BASE_COMMIT, evidence)
    plan = reference_schedule(evidence)
    records, historical = validate_boundaries(train, evidence, plan)
    policy = load_reviewed_policy(policy_path, policy_sha)
    if any((v["relative_episode"], v["frame"]) not in historical for v in policy.get("historical_findings", [])):
        raise ValueError("Review references an unknown historical anomaly")
    source = source_manifest()
    validity_parts, anomalies, episodes = [], [], []
    for rec in records:
        episode = read_episode(train, rec)
        try:
            validity, items, timing = audit_episode(episode, rec, policy)
        except (ValueError, KeyError, TypeError) as exc:
            # The byte-verified episode is structurally unqualified. Preserve
            # its original positions and the audit evidence for review.
            n = rec["num_frames"]
            state = np.zeros(n, dtype=bool)
            validity = JointValidityPlan(state, state, state, np.full(n, Reason.EPISODE_REVIEW_REQUIRED, dtype="<u2"),
                                         np.arange(n, dtype="<i4"))
            timing = {"status": "episode_review_required", "detail": str(exc)}
            items = [{
                "episode": rec["relative_episode"], "episode_json_sha256": rec["episode_json_sha256"],
                "frame": frame, "global_index": rec["global_offset"] + frame,
                "original_invalid_action_indices": rec["invalid_action_indices"],
                "original_episode_max_pose_label_mismatch_mm": rec["max_pose_label_mismatch_mm"],
                "label_xyz_m": None, "label_spatial_rotvec_rad": None, "measured_xyz_m": None,
                "measured_spatial_rotation_matrix": None, "xyz_residual_m": None, "rotation_residual_rad": None,
                "q_rad": None, "qdot_rad_s": None, "timestamps_s": None, "qdot_residual_rad_s": None,
                "release_frame": rec["release_frame"], "retained_terminal": rec["end_exclusive"] - 1,
                "original_terminal": n - 1, "classification": "unresolved", "review_evidence": None,
                "decision_reason": "episode_checks_failed_diagnostics_unavailable",
                "reason_codes": [Reason.EPISODE_REVIEW_REQUIRED.name], "transition_joint_mask": [False] * 6,
                "anchor_observation_valid": False, "segment_before_after": [frame, frame + 1],
            } for frame in rec["invalid_action_indices"] if frame != n - 1]
        validity_parts.append(validity)
        anomalies.extend(items)
        episodes.append({"episode": rec["relative_episode"], "episode_json_sha256": rec["episode_json_sha256"], **timing})
    validity = JointValidityPlan(*(np.concatenate([getattr(v, field) for v in validity_parts])
                                  for field in JointValidityPlan.__annotations__))
    if len(validity.joint) != ORIGINAL or len(anomalies) != 27:
        raise ValueError("Unexpected audit frame or anomaly count")
    coverage = scheduled_coverage(plan, validity, anomalies)
    if tuple(coverage[key] for key in ("natural_candidates", "unique_scheduled_anchors", "historical_anchor_draws",
                                      "historical_affected_draws", "historical_distinct_affected_anchors")) != (
                                          NATURAL, 271925, 71, 2630, 752):
        raise ValueError("Frozen population or historical anomaly count drift")
    output.mkdir(parents=False, exist_ok=False)
    with (output / "validity.npz").open("xb") as stream:
        np.savez_compressed(stream, **vars(validity))
    alternative = None
    if coverage["unusable_draws"]:
        alternative = write_json(output / "alternative_proposal.json", {
            "schema": "xr1_joint_schedule_alternative_proposal_v1", "status": "UNAPPROVED_PROPOSAL",
            "proposed_experiment": "joint_observation_relative_rescheduled_v2",
            "original_schedule_sha256": SCHEDULE, "excluded_draws": coverage["unusable_draws"],
            "excluded_unique_anchors": len({row["global_index"] for row in coverage["failures"]}),
            "procedure": [
                "Review all unusable draws and eligible natural anchors by task.",
                "Predeclare replacement weights and compare original and proposed per-task draws.",
                "Freeze proposed arrays and seed under a new experiment identity for independent review.",
            ],
        })
    receipt = {
        "schema": "xr1_joint_train_audit_v1", "representation": JOINT,
        "data_scope": "frozen_job6271818_train_allowlist", "train_root": str(train),
        "reference_evidence": str(evidence), "policy_path": str(Path(policy_path).resolve(strict=True)),
        "policy_sha256": policy_sha, "source_manifest_sha256": write_json(output / "source.json", source),
        "baseline": {"manifest": MANIFEST, "schedule": SCHEDULE, "boundaries": BOUNDARIES,
                     "effective_config": EFFECTIVE, "recipe": RECIPE, "commit": BASE_COMMIT},
        "validity_sha256": file_sha(output / "validity.npz"),
        "anomalies_sha256": write_json(output / "anomalies.json", anomalies),
        "episodes_sha256": write_json(output / "episodes.json", episodes),
        "alternative_proposal_sha256": alternative,
        "coverage": coverage, "calibrated_fk": "unavailable", "verified_physical_limits": "unavailable",
        "timing_kind": policy["timing"]["kind"],
    }
    write_json(output / AUDIT, receipt)
    print(f"JOINT_AUDIT={output / AUDIT} UNUSABLE_DRAWS={coverage['unusable_draws']}")
    return coverage["unusable_draws"] == 0


def verify_schedule(directory):
    directory = Path(directory)
    audit, validity, plan = read_audit(directory)
    anomalies = json.loads((directory / "anomalies.json").read_bytes())
    coverage = scheduled_coverage(plan, validity, anomalies)
    if coverage != audit["coverage"] or coverage["unusable_draws"]:
        raise ValueError("Exact schedule gate failed; review audit and separate alternative proposal")
    receipt = {"schema": "xr1_joint_exact_schedule_v1", "status": "PASS",
               "audit_sha256": file_sha(directory / AUDIT), "validity_sha256": audit["validity_sha256"],
               "schedule_sha256": SCHEDULE, "unusable_draws": 0}
    path = directory / SCHEDULE_RECEIPT
    if path.exists():
        if read_schedule(directory, audit) != receipt:
            raise ValueError("Conflicting existing schedule receipt")
    else:
        write_json(path, receipt)
    print(f"VERIFY_EXACT_SCHEDULE=PASS draws={DRAWS}")


def compute_stats(directory, population):
    directory = Path(directory)
    audit, validity, plan = read_audit(directory)
    ref = Path(audit["reference_evidence"])
    baseline = json.loads((ref / "effective_model_data_config.json").read_bytes())["data"]["params"]["train_datasets"]
    recipe = json.loads((ref / "alignment_recipe.json").read_bytes())
    inherited = {name: array_f32(baseline[name]) for name in ("mean", "std", "q01", "q99")}
    for name, array in inherited.items():
        if array_sha(array) != recipe["normalization_sha256"][name]:
            raise ValueError(f"Inherited canonical array hash mismatch: {name}")
    for name, digest in STATE_HASHES.items():
        if array_sha(inherited[name]) != digest:
            raise ValueError("Historical q01/q99 identity drift")
    moments = PopulationMoments()
    cursor = invalid_observations = gripper_mask_changes = motionless_anchors = 0
    with tempfile.TemporaryDirectory(prefix=".quantiles-", dir=directory) as tmp:
        samples = np.memmap(Path(tmp) / "samples", dtype="<f8", mode="w+", shape=(NATURAL, 30, 7))
        for rec in plan.records.values():
            episode = read_episode(audit["train_root"], rec)
            q, _, _, _, _, actions = episode_fields(episode)
            v = validity.slice(rec)
            lo, terminal = rec["first_keep"], rec["end_exclusive"] - 1
            for start in range(lo, terminal, 512):
                anchors = np.arange(start, min(start + 512, terminal))
                raw, mask = build_observation_relative_targets(q, actions[:, 6], anchors, v.observation,
                                                              v.joint, v.gripper, terminal)
                raw, mask = raw[:, :, :7], mask[:, :, :7]
                moments.update(raw, mask)
                samples[cursor:cursor + len(anchors)] = np.where(mask, raw, np.nan)
                cursor += len(anchors)
                invalid_observations += int((~v.observation[anchors]).sum())
                motionless_anchors += int((~mask[:, 0, 0]).sum())
                old_grip = anchors[:, None] + np.arange(30) < terminal
                gripper_mask_changes += int((old_grip != mask[:, :, 6]).sum())
        if cursor != NATURAL or population != POPULATION:
            raise ValueError("Wrong natural candidate population")
        if np.any(moments.count == 0):
            write_json(directory / "statistics_failure.json", {
                "code": "ZERO_COUNT_ACTIVE_CHANNEL", "audit_sha256": file_sha(directory / AUDIT),
                "counts": moments.count.tolist(),
            })
        mu, sigma = moments.finalize()
        mean, std = np.zeros((2, 30, 60), dtype="<f4")
        mean[:, :7], std[:, :7] = mu, sigma
        if gripper_mask_changes == 0:
            mean[:, 6], std[:, 6] = inherited["mean"][:, 6], inherited["std"][:, 6]
        scale = std[:, :7] + ACTION_EPS
        report = []
        pathologic = False
        for row, dim in np.ndindex(30, 7):
            x = np.asarray(samples[:, row, dim])
            x = x[np.isfinite(x)]
            if len(x) != moments.count[row, dim]:
                raise ValueError("Quantile population disagrees with moment counts")
            with np.errstate(over="ignore", invalid="ignore"):
                z = array_f32((x - mean[row, dim]) / scale[row, dim])
            finite = np.isfinite(z)
            outliers = int((np.abs(z[finite]) > 8).sum())
            # Float32 overflow is unconditionally unqualified. Scales at or below
            # epsilon require independent review, including the inherited gripper.
            pathologic |= not bool(finite.all())
            report.append({"row": row, "channel": dim, "count": len(x),
                           "excluded": NATURAL - len(x), "population_mean": float(mu[row, dim]),
                           "population_std": float(sigma[row, dim]), "mean_f32": float(mean[row, dim]),
                           "std_f32": float(std[row, dim]), "exact_zero_variance": bool(sigma[row, dim] == 0),
                           "effective_denominator": float(scale[row, dim]),
                           "near_zero_saved_scale": bool(std[row, dim] <= ACTION_EPS),
                           "raw_quantiles": np.quantile(x, QUANTILES).tolist(),
                           "normalized_quantiles": np.quantile(z[finite], QUANTILES).tolist() if finite.any() else None,
                           "normalized_outlier_abs_gt_8": outliers, "normalized_nonfinite": int((~finite).sum())})
        del samples
    # Compare against a separately reviewed bound when supplied. This is a gate,
    # never a clipping threshold, and an absent bound leaves the scale in review.
    policy = load_reviewed_policy(audit["policy_path"], audit["policy_sha256"])
    scale_review = policy.get("normalization_gate")
    bound = None
    if scale_review is not None:
        from mibot.utils.doosan_joint_validity import positive_number
        bound = scale_review["max_abs_normalized"]
        if not positive_number(bound):
            raise ValueError("Invalid reviewed normalization gate")
        checked_file(contained(Path(audit["policy_path"]).parent, scale_review["path"]), scale_review["sha256"])
        pathologic |= any(r["normalized_quantiles"] is None or
                          max(abs(r["normalized_quantiles"][0]), abs(r["normalized_quantiles"][-1])) > bound
                          for r in report)
    near = any(row["near_zero_saved_scale"] for row in report)
    status = "REJECTED" if pathologic else ("REVIEW_REQUIRED" if near or bound is None else "PASS")
    arrays = {}
    for name, values in dict(mean=mean, std=std, q01=inherited["q01"], q99=inherited["q99"]).items():
        target = directory / f"{name}.npy"
        with target.open("xb") as stream:
            np.save(stream, values, allow_pickle=False)
        arrays[name] = {"array_sha256": array_sha(values), "file_sha256": file_sha(target)}
    write_json(directory / STATS, {
        "schema": "xr1_joint_normalization_v1", "audit_sha256": file_sha(directory / AUDIT),
        "validity_sha256": audit["validity_sha256"], "source_manifest_sha256": audit["source_manifest_sha256"],
        "policy_sha256": audit["policy_sha256"], "manifest_sha256": MANIFEST, "schedule_sha256": SCHEDULE,
        "population": population, "candidate_anchors": cursor, "invalid_anchor_observations": invalid_observations,
        "anchors_without_joint_targets": motionless_anchors,
        "gripper_mask_changes_in_retained_view": gripper_mask_changes,
        "gripper_policy": ("inherited_same_targets_and_mask" if not gripper_mask_changes else
                           "recomputed_due_to_changed_gripper_supervision_mask"),
        "historical_gripper_and_state_source_file_sha256": EFFECTIVE,
        "historical_gripper_column_array_sha256": {k: array_sha(inherited[k][:, 6]) for k in ("mean", "std")},
        "arrays": arrays, "quantile_probabilities": QUANTILES, "cells": report,
        "scale_status": status, "reviewed_max_abs_normalized": bound, "action_epsilon": ACTION_EPS,
    })
    read_stats(directory, audit)
    print(f"JOINT_STATS={status} natural_candidates={cursor}")
    return status == "PASS"


def verify_artifacts(directory):
    from mibot.utils.doosan_joint_artifacts import verified_training_artifacts
    *_, contract = verified_training_artifacts(directory)
    print(canonical_json(contract).decode(), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    source = sub.add_parser("verify-source")
    source.add_argument("--base-commit", required=True)
    source.add_argument("--evidence", required=True)
    src = sub.add_parser("source-manifest")
    src.add_argument("--output", type=Path)
    audit = sub.add_parser("audit")
    audit.add_argument("--train-root", required=True)
    audit.add_argument("--reference-evidence", required=True)
    audit.add_argument("--output", required=True)
    audit.add_argument("--policy", default=os.environ.get("XR1_JOINT_POLICY"))
    audit.add_argument("--policy-sha256", default=os.environ.get("XR1_JOINT_POLICY_SHA256"))
    stats = sub.add_parser("stats")
    stats.add_argument("--population", choices=[POPULATION], required=True)
    schedule = sub.add_parser("verify-schedule")
    schedule.add_argument("--require-exact-job6271818", action="store_true", required=True)
    check = sub.add_parser("check-loader")
    check.add_argument("--workers", type=int, nargs="+", required=True)
    verify = sub.add_parser("verify-artifacts")
    for command in (stats, schedule, check, verify):
        command.add_argument("--audit", required=True)
    args = parser.parse_args()
    if args.command == "verify-source":
        verify_source(args.base_commit, args.evidence)
    elif args.command == "source-manifest":
        manifest = source_manifest()
        if args.output:
            print(write_json(args.output, manifest))
        else:
            print(canonical_json(manifest).decode(), end="")
    elif args.command == "audit":
        if not args.policy or not args.policy_sha256:
            parser.error("audit requires a reviewed --policy and --policy-sha256")
        return 0 if audit_train(args.train_root, args.reference_evidence, args.output, args.policy, args.policy_sha256) else 2
    elif args.command == "stats":
        return 0 if compute_stats(args.audit, args.population) else 2
    elif args.command == "verify-schedule":
        verify_schedule(args.audit)
    elif args.command == "check-loader":
        from tools.xr1_joint_loader_gate import check_loader
        check_loader(args.audit, args.workers)
    else:
        verify_artifacts(args.audit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
