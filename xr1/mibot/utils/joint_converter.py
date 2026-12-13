"""Offline raw Git and checksum-pinned workstation converter evidence."""
import hashlib
import io
import json
import re
import subprocess
import tarfile
from pathlib import Path

from mibot.utils.doosan_action_contract import checked_file, contained, file_sha, write_json
from mibot.utils.doosan_joint_validity import CONVERTER_COMMIT, NOMINAL_PERIOD

FILES = (
    "docs/doosan_force_proprio_semantics_v1.md",
    "docs/doosan_gripper_semantics_v1.md",
    "docs/doosan_xr1_exchange_v1.md",
    "src/doosan_forcevla_data/convert/doosan_processed_to_xr1_json.py",
)
WORKSTATION_REPO = Path("/home/ktt_rc/robotics_thesis/forcevla_lab/doosan-forcevla-data-tools")
SCHEMA = "doosan-xr1-joint-converter-source-v1"
POLICY = "doosan_joint_validity_untrimmed_v2"
WORKSTATION_SCHEMA = "doosan-xr1-joint-converter-workstation-v1"
WORKSTATION_ARCHIVE = "doosan_converter_29776c5_20261211.tar.gz"
WORKSTATION_SHA = "809bb4c075936672c3fb199febd8acd74339b7c739d7e616dbb56bc048a3e4c5"
HANDOFF = "master_handoff.md"
HANDOFF_SHA = "90ed7c3f8bbc8ec691dd55178a604e5782edc42254ab267f718487b3ba2336a7"
DOCUMENTED_TIMING = "documented_nominal_diagnostic_only"
GRIPPER_HORIZON = "consecutive_reference_grid_keep_gap_row_label_stop_before_later_exported_rows"
WORKSTATION_PROVENANCE = "checksum_pinned_workstation_export_with_matching_listed_git_blobs"


def git_hash(kind, raw):
    return hashlib.sha1(f"{kind} {len(raw)}\0".encode() + raw).hexdigest()


def workstation_members(raw):
    """Read bytes directly from explicit regular members. Never extract paths."""
    expected = set(FILES) | {"commit.txt", "git_tree.txt", "SHA256SUMS"}
    directories = {str(parent) for name in expected for parent in Path(name).parents}
    files, seen = {}, set()
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        for entry in archive:
            name = "." if entry.name in (".", "./") else entry.name.removeprefix("./")
            if name in seen:
                raise ValueError(f"Duplicate converter archive member: {name}")
            seen.add(name)
            if entry.isdir() and name in directories and entry.size == 0:
                continue
            if entry.type != tarfile.REGTYPE or name not in expected:
                raise ValueError(f"Unexpected converter archive member: {name}")
            with archive.extractfile(entry) as stream:
                files[name] = stream.read()
    if set(files) != expected:
        raise ValueError("Incomplete workstation archive")
    validate_workstation_members(files)
    return files


def validate_workstation_members(files):
    expected = set(FILES) | {"commit.txt", "git_tree.txt"}
    checksums = {}
    for line in files["SHA256SUMS"].decode("utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if not match or match[2] not in expected or match[2] in checksums:
            raise ValueError("Unexpected internal converter checksum entry")
        checksums[match[2]] = match[1]
    if set(checksums) != expected or any(hashlib.sha256(files[name]).hexdigest() != sha
                                         for name, sha in checksums.items()):
        raise ValueError("Internal converter checksums differ")
    metadata = files["commit.txt"].decode("utf-8").splitlines()
    if not metadata or metadata[0] != f"commit {CONVERTER_COMMIT}":
        raise ValueError("Wrong listed converter commit")
    listed = {}
    for line in files["git_tree.txt"].decode("utf-8").splitlines():
        match = re.fullmatch(r"100(?:644|755) blob ([0-9a-f]{40})\t(.+)", line)
        if not match or match[2] not in FILES or match[2] in listed:
            raise ValueError("Unexpected converter tree listing entry")
        listed[match[2]] = match[1]
    if listed != {name: git_hash("blob", files[name]) for name in FILES}:
        raise ValueError("Listed converter Git blobs differ")
    return listed


def workstation_evidence(raw, handoff):
    if hashlib.sha256(raw).hexdigest() != WORKSTATION_SHA:
        raise ValueError("Unpinned workstation converter archive SHA256")
    if hashlib.sha256(handoff).hexdigest() != HANDOFF_SHA:
        raise ValueError("Unpinned historical handoff SHA256")
    files = workstation_members(raw)
    spec = dict(schema=WORKSTATION_SCHEMA, commit=CONVERTER_COMMIT,
                provenance=WORKSTATION_PROVENANCE, archive_sha256=WORKSTATION_SHA,
                git_blob_ids=validate_workstation_members(files),
                documentary_source=dict(file=HANDOFF, sha256=HANDOFF_SHA),
                files={name: hashlib.sha256(data).hexdigest() for name, data in
                       {**files, WORKSTATION_ARCHIVE: raw, HANDOFF: handoff}.items()})
    return spec, {**files, WORKSTATION_ARCHIVE: raw, HANDOFF: handoff}


def import_workstation(archive, handoff, output):
    spec, files = workstation_evidence(archive.read_bytes(), handoff.read_bytes())
    output.mkdir(exist_ok=False)
    for name, raw in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    manifest = output / "converter.json"
    checksum = write_json(manifest, spec)
    verify(manifest, checksum)
    return checksum


def export(repo, target):
    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(repo), *args])

    commit = git("cat-file", "commit", CONVERTER_COMMIT)
    content = {name: git("show", f"{CONVERTER_COMMIT}:{name}") for name in FILES}
    dirs = {str(parent) for name in FILES for parent in Path(name).parents}
    for path in dirs:
        oid = f"{CONVERTER_COMMIT}^{{tree}}" if path == "." else f"{CONVERTER_COMMIT}:{path}"
        content[f"objects/{git('rev-parse', oid).decode().strip()}"] = git("cat-file", "tree", oid)
    content["objects/commit"] = commit
    target.mkdir(exist_ok=False)
    for name, raw in content.items():
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    manifest = target / "converter.json"
    checksum = write_json(manifest, {"schema": SCHEMA, "commit": CONVERTER_COMMIT,
                                     "files": {name: file_sha(target / name) for name in content}})
    verify(manifest, checksum)
    return checksum


def tree_entries(raw):
    entries = {}
    while raw:
        head, sep, body = raw.partition(b"\0")
        mode, name = head.split(b" ", 1)
        if not sep or len(body) < 20:
            raise ValueError("Invalid converter tree proof")
        entries[name.decode()] = (mode, body[:20].hex())
        raw = body[20:]
    return entries


def verify(manifest, checksum):
    manifest = checked_file(manifest, checksum).resolve(strict=True)
    spec = json.loads(manifest.read_bytes())
    if spec["schema"] == WORKSTATION_SCHEMA:
        expected, files = workstation_evidence(
            contained(manifest.parent, WORKSTATION_ARCHIVE).read_bytes(),
            contained(manifest.parent, HANDOFF).read_bytes(),
        )
        if spec != expected or any(contained(manifest.parent, name).read_bytes() != raw
                                   for name, raw in files.items()):
            raise ValueError("Portable workstation evidence differs from the pinned export")
        return spec
    if spec["schema"] != SCHEMA or spec["commit"] != CONVERTER_COMMIT:
        raise ValueError("Wrong converter evidence identity")
    files = {name: checked_file(contained(manifest.parent, name), sha).read_bytes()
             for name, sha in spec["files"].items()}
    commit = files["objects/commit"]
    if git_hash("commit", commit) != CONVERTER_COMMIT:
        raise ValueError("Converter Git commit proof mismatch")
    root, = re.fullmatch(rb"tree ([0-9a-f]{40})", commit.splitlines()[0]).groups()
    visited = {"objects/commit"}
    for name in FILES:
        oid = root.decode()
        parts = Path(name).parts
        for index, part in enumerate(parts):
            key = f"objects/{oid}"
            visited.add(key)
            tree = files[key]
            if git_hash("tree", tree) != oid:
                raise ValueError("Converter Git tree proof mismatch")
            mode, oid = tree_entries(tree)[part]
            expected = (b"100644", b"100755") if index == len(parts) - 1 else (b"40000",)
            if mode not in expected:
                raise ValueError("Unexpected converter source path type")
        if git_hash("blob", files[name]) != oid:
            raise ValueError(f"Converter source blob differs: {name}")
        visited.add(name)
    if set(files) != visited:
        raise ValueError("Unexpected converter evidence files")
    return spec


def load_policy(manifest, converter_sha, policy_path, policy_sha, manifest_sha):
    from mibot.utils.doosan_action_contract import JOINT_ORDER

    spec = verify(manifest, converter_sha)
    path = checked_file(policy_path, policy_sha).resolve(strict=True)
    policy = json.loads(path.read_bytes())
    fixed = dict(schema=POLICY, converter_sha256=converter_sha, converter_commit=CONVERTER_COMMIT,
                 train_manifest_sha256=manifest_sha, joint_order=list(JOINT_ORDER),
                 joint_unit="rad", joint_velocity_unit="rad/s",
                 controller_alignment="same_selected_RobotStateRt_record_q_qdot_tcp",
                 timing=DOCUMENTED_TIMING, nominal_period_seconds=NOMINAL_PERIOD,
                 nominal_timing_document_sha256=HANDOFF_SHA,
                 source_target_index_offset=1,
                 nonterminal_gripper="next_source_record_binary",
                 gripper_horizon=GRIPPER_HORIZON,
                 terminal_gripper="next_source_record_binary")
    if any(policy.get(key) != value for key, value in fixed.items()):
        raise ValueError("Joint source review does not bind the required semantics")
    timing_base = Path(manifest).parent if spec["schema"] == WORKSTATION_SCHEMA else path.parent
    checked_file(contained(timing_base, HANDOFF), HANDOFF_SHA)
    for purpose in ("units_order_and_alignment", "timing", "next_gripper_and_terminal", "source_index_convention"):
        citations = policy["citations"][purpose]
        if not citations:
            raise ValueError(f"Missing converter source citations: {purpose}")
        for citation in citations:
            allowed = (HANDOFF,) if purpose == "timing" else FILES
            if citation["file"] not in allowed or not citation["reason"].strip():
                raise ValueError(f"Missing substantive source review: {purpose}")
            base = timing_base if purpose == "timing" else Path(manifest).parent
            count = len(contained(base, citation["file"]).read_bytes().splitlines())
            first, last = citation["lines"]
            if not 1 <= first <= last <= count:
                raise ValueError(f"Invalid converter source citation: {purpose}")
    seen = set()
    for entry in policy.get("historical_findings", []):
        key = (entry["relative_episode"], entry["frame"])
        if (key in seen or entry["classification"] not in ("tcp_label_only", "joint_issue")
                or entry["basis"] not in ("independent_controller_record_alignment_review",
                                          "converter_label_corruption_review", "calibrated_fk_and_record_review")
                or not entry["reason"].strip()):
            raise ValueError("Historical finding requires independent source or record evidence")
        if entry.get("verified_adjacent_despite_export_index_gap"):
            raise ValueError("V2 reference-grid supervision cannot cross an export index gap")
        seen.add(key)
        checked_file(contained(path.parent, entry["path"]), entry["sha256"])
    continuity = policy.get("continuity")
    if continuity is not None:
        import numpy as np

        bounds = np.asarray(continuity["max_step_delta_rad"], dtype=np.float64)
        if bounds.shape != (6,) or not np.isfinite(bounds).all() or np.any(bounds <= 0) or not continuity["reason"].strip():
            raise ValueError("Continuity requires six justified step thresholds in radians")
        checked_file(contained(path.parent, continuity["path"]), continuity["sha256"])
    return policy, spec


def policy_template(converter_sha, manifest_sha):
    return dict(schema=POLICY, converter_sha256=converter_sha, converter_commit=CONVERTER_COMMIT,
                train_manifest_sha256=manifest_sha, joint_order=[f"J{i}" for i in range(1, 7)],
                joint_unit="rad", joint_velocity_unit="rad/s",
                controller_alignment="same_selected_RobotStateRt_record_q_qdot_tcp",
                timing=DOCUMENTED_TIMING, nominal_period_seconds=NOMINAL_PERIOD,
                nominal_timing_document_sha256=HANDOFF_SHA, source_target_index_offset=1,
                nonterminal_gripper="next_source_record_binary", gripper_horizon=GRIPPER_HORIZON, terminal_gripper=None,
                citations={name: []
                           for name in ("units_order_and_alignment", "timing", "next_gripper_and_terminal",
                                        "source_index_convention")},
                continuity=None, historical_findings=[])
