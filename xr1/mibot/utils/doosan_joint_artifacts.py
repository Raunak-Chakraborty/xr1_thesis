"""Verification shared by preparation, runtime workers and the launch gate."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from mibot.utils.doosan_action_contract import (
    BASE_COMMIT, BOUNDARIES, EFFECTIVE, JOINT, MANIFEST, RECIPE, SCHEDULE, STATE_HASHES,
    ActionContract, array_sha, canonical_json, checked_file, contained, file_sha, require_sha, sha256,
    validate_action_contract,
)
from mibot.utils.doosan_joint_action import validate_action_stats
from mibot.utils.doosan_joint_validity import (
    JointValidityPlan, load_reviewed_policy, reference_schedule,
)

REPO = Path(__file__).resolve().parents[3]
EXPERIMENT = REPO / "xr1/experiments" / JOINT
FILES = ("mean", "std", "q01", "q99")
AUDIT = "audit.json"
SCHEDULE_RECEIPT = "schedule.json"
STATS = "statistics.json"
LOADER = "loader.json"
PREFLIGHT = "preflight.json"


def git(*args):
    return subprocess.check_output(["git", "-C", str(REPO), *args])


def source_manifest():
    listing = git("ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "xr1").decode()
    names = {name for name in listing.split("\0") if name and
             (Path(name).suffix in (".py", ".sh", ".sbatch", ".yaml", ".yml", ".toml")
              or name == f"xr1/experiments/{JOINT}/experiment_contract.json")}
    return {
        "commit": git("rev-parse", "HEAD").decode().strip(),
        "baseline_commit": BASE_COMMIT,
        "files": {name: file_sha(contained(REPO, name)) for name in sorted(names)},
    }


def approved_source(expected_sha):
    current = source_manifest()
    if sha256(canonical_json(current)) != require_sha(expected_sha):
        raise ValueError("Current source manifest differs from approved source")
    if current["commit"] == BASE_COMMIT or subprocess.run(
        ["git", "-C", str(REPO), "merge-base", "--is-ancestor", BASE_COMMIT, current["commit"]],
        check=False,
    ).returncode:
        raise ValueError("Training requires a reviewed descendant implementation commit")
    for name in current["files"]:
        if sha256(git("show", f"{current['commit']}:{name}")) != current["files"][name]:
            raise ValueError(f"Source file differs from approved commit: {name}")
    return current


def read_receipt(path, schema):
    result = json.loads(Path(path).read_bytes())
    if not isinstance(result, dict) or result.get("schema") != schema:
        raise ValueError(f"Unexpected receipt schema: {path}")
    return result


def read_audit(directory, *, verify_inputs=True):
    directory = Path(directory).resolve(strict=True)
    audit = read_receipt(directory / AUDIT, "xr1_joint_train_audit_v1")
    if audit["representation"] != JOINT or audit["data_scope"] != "frozen_job6271818_train_allowlist":
        raise ValueError("Unexpected audit scope")
    if audit["baseline"] != {"manifest": MANIFEST, "schedule": SCHEDULE, "boundaries": BOUNDARIES,
                             "effective_config": EFFECTIVE, "recipe": RECIPE, "commit": BASE_COMMIT}:
        raise ValueError("Unexpected audit provenance")
    source_path = checked_file(directory / "source.json", audit["source_manifest_sha256"])
    source = json.loads(source_path.read_bytes())
    if verify_inputs:
        if source_manifest() != source:
            raise ValueError("Audit source no longer matches current source")
        load_reviewed_policy(audit["policy_path"], audit["policy_sha256"])
    validity = JointValidityPlan.load(directory / "validity.npz", audit["validity_sha256"])
    checked_file(directory / "anomalies.json", audit["anomalies_sha256"])
    checked_file(directory / "episodes.json", audit["episodes_sha256"])
    if audit["coverage"]["unusable_draws"]:
        checked_file(directory / "alternative_proposal.json", audit["alternative_proposal_sha256"])
    plan = reference_schedule(audit["reference_evidence"])
    return audit, validity, plan


def read_schedule(directory, audit):
    path = Path(directory) / SCHEDULE_RECEIPT
    receipt = read_receipt(path, "xr1_joint_exact_schedule_v1")
    if (receipt["audit_sha256"] != file_sha(Path(directory) / AUDIT)
            or receipt["validity_sha256"] != audit["validity_sha256"]
            or receipt["schedule_sha256"] != SCHEDULE or receipt["unusable_draws"] != 0
            or audit["coverage"]["unusable_draws"] != 0
            or receipt["status"] != "PASS"):
        raise ValueError("Exact schedule is unqualified")
    return receipt


def read_stats(directory, audit, *, require_scale_review=False):
    directory = Path(directory)
    stats = read_receipt(directory / STATS, "xr1_joint_normalization_v1")
    if (stats["audit_sha256"] != file_sha(directory / AUDIT)
            or stats["validity_sha256"] != audit["validity_sha256"]
            or stats["source_manifest_sha256"] != audit["source_manifest_sha256"]
            or stats["policy_sha256"] != audit["policy_sha256"]
            or stats["population"] != "natural-retained-eligible"
            or stats["schedule_sha256"] != SCHEDULE
            or stats["manifest_sha256"] != MANIFEST):
        raise ValueError("Normalization does not match audit, policy or data")
    arrays = {}
    if set(stats["arrays"]) != set(FILES):
        raise ValueError("Normalization array inventory mismatch")
    for name in FILES:
        info = stats["arrays"][name]
        array = np.load(checked_file(directory / f"{name}.npy", info["file_sha256"]), allow_pickle=False)
        shape = (1, 60) if name in STATE_HASHES else (30, 60)
        if (array.dtype != np.dtype("<f4") or array.shape != shape or not array.flags.c_contiguous
                or not np.isfinite(array).all() or array_sha(array) != info["array_sha256"]
                or (name in STATE_HASHES and array_sha(array) != STATE_HASHES[name])):
            raise ValueError(f"Invalid normalization array: {name}")
        arrays[name] = array
    validate_action_stats(arrays["mean"], arrays["std"])
    if require_scale_review and stats["scale_status"] != "PASS":
        verify_scale_review(directory, stats)
    return stats, arrays


def verify_scale_review(directory, stats):
    if stats["scale_status"] != "REVIEW_REQUIRED" or stats["reviewed_max_abs_normalized"] is None:
        raise ValueError("Normalization lacks a qualified bound or exceeded that bound")
    review_path = os.environ.get("XR1_JOINT_SCALE_REVIEW")
    digest = os.environ.get("XR1_JOINT_SCALE_REVIEW_SHA256")
    if not review_path or not digest:
        raise ValueError("Near-zero active scales require an independently approved receipt")
    review = read_receipt(checked_file(review_path, digest), "xr1_joint_near_zero_scale_review_v1")
    affected = [[r["row"], r["channel"]] for r in stats["cells"] if r["near_zero_saved_scale"]]
    if (review["stats_sha256"] != file_sha(Path(directory) / STATS) or review["decision"] != "approved"
            or review["affected_cells"] != affected or not review["reason"]):
        raise ValueError("Scale review differs from the frozen statistics and affected cells")
    return digest


def verified_training_artifacts(directory):
    directory = Path(directory).resolve(strict=True)
    audit, validity, plan = read_audit(directory)
    read_schedule(directory, audit)
    stats, arrays = read_stats(directory, audit, require_scale_review=True)
    contract = ActionContract(
        file_sha(directory / AUDIT), file_sha(directory / STATS),
        file_sha(directory / SCHEDULE_RECEIPT), audit["policy_sha256"], audit["source_manifest_sha256"],
    ).to_dict()
    return audit, validity, plan, stats, arrays, contract


def verify_runtime_contract(directory, expected):
    validate_action_contract(expected)
    result = verified_training_artifacts(directory)
    validate_action_contract(expected, result[-1])
    return result
