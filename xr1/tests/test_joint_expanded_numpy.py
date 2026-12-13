"""Small CPU fixtures for the untrimmed joint runtime contract."""
import hashlib
import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mibot.utils import joint_expanded_contract as c
from mibot.utils import joint_converter as converter
from mibot.utils.doosan_checkpoint_dispatch import reject_expanded_joint_checkpoint
from mibot.utils.doosan_joint_action import build_observation_relative_targets, decode_joint_targets
from mibot.utils.doosan_joint_validity import Reason
from mibot.utils.joint_expanded_audit import audit_episode, compute_statistics
from mibot.utils.joint_expanded_schedule import JointSchedule, make_proposal


def action_contract(*, review=None):
    return c.action_contract(
        source_sha="a" * 64, audit_sha="b" * 64, stats_sha="c" * 64, schedule_sha=c.SCHEDULE_SHA,
        policy_sha="d" * 64, converter_sha="e" * 64, review_sha=review,
        normalization=dict(c.STATE_HASHES, mean="1" * 64, std="2" * 64),
    )


def episode(n=35, gap=False):
    index = np.arange(n)
    ref = index.copy()
    if gap:
        ref[5:] += 2
    q = np.tile((index / 8)[:, None], (1, 6))
    q[:3] = 0
    q[:, 1] = 0
    grip = (index >= n - 4).astype(float)
    labels = np.zeros((n, 7))
    labels[:-1, 6] = grip[1:]
    labels[-1, 6] = 1
    obj = {"num_frames": n, "time": "episode-name",
           "proprios": {"joint_pos": q.tolist(), "joint_vel": (q * 0).tolist(),
                        "tcp_pos": (q[:, :3] * 0).tolist(), "tcp_rotvec": (q[:, :3] * 0).tolist(),
                        "gripper": grip.tolist()},
           "actions": {"semantic": labels.tolist()},
           "xr1_export": dict(schema_version="doosan_xr1_exchange_v1", state_source_field="observation_state_25d",
                              action_source_field="action_7d", action_transform="identity_pass_through",
                              camera_order=["external_camera_2", "tcp_camera"], reference_indices=ref.tolist(),
                              action_target_reference_indices=(ref + 1).tolist(), source_processed_episode="fixture")}
    record = dict(relative_episode="e.json", num_frames=n, global_offset=0, first_keep=0, end_exclusive=n,
                  invalid_action_indices=[4, n - 1] if gap else [n - 1], max_pose_label_mismatch_mm=0.1)
    return obj, record


def targets(obj, validity, anchors):
    q = np.array(obj["proprios"]["joint_pos"])
    labels = np.array(obj["actions"]["semantic"])[:, 6]
    return build_observation_relative_targets(
        q, labels, np.array(anchors), validity.observation, validity.joint, validity.gripper, len(q) - 1,
        terminal_gripper=True, gripper_breaks=(validity.reasons & int(Reason.EXPORTED_REFERENCE_GAP)) != 0,
    )


class JointExpandedNumpyTests(unittest.TestCase):
    def test_joint_walltime_and_checkpoint_reserve(self):
        from mibot.utils import tcp_expanded_contract as tcp
        self.assertEqual(c.ALLOCATION_SECONDS, 86100)
        self.assertEqual(c.CHECKPOINT_RESERVE_SECONDS, 1200)
        self.assertEqual(c.STOP_AFTER_SECONDS, 84900)
        self.assertEqual(c.TRAINER_CONFIG['stop_after_seconds'], 84900)
        self.assertEqual(tcp.STOP_AFTER_SECONDS, 83700)
        script = (c.KIT / 'train_joint.sbatch').read_text()
        self.assertIn('#SBATCH --time=23:55:00\n', script)
        self.assertIn('#SBATCH --signal=B:USR1@1200\n', script)
        self.assertIn('23h35_elapsed_fallback', (c.SOURCE_ROOT / 'xr1/tools/train_joint_expanded.py').read_text())

    def test_terminal_stationary_release_and_gap(self):
        obj, record = episode(gap=True)
        v, rows, info = audit_episode(obj, record, {"terminal_gripper": "next_source_record_binary"})
        q = np.array(obj["proprios"]["joint_pos"])
        raw, mask = targets(obj, v, [0, len(q) - 2])
        self.assertEqual(info["initial_exact_stationary_transitions"], 2)
        self.assertEqual(rows[0]["classification"], "source_index_discontinuity")
        self.assertTrue(mask[0, :4, :7].all())
        self.assertFalse(mask[0, 4:, :6].any())
        self.assertTrue(mask[0, 4, 6])
        self.assertFalse(mask[0, 5:].any())
        self.assertTrue(mask[1, 1, 6])
        self.assertFalse(mask[1, 1, :6].any())
        self.assertFalse(mask[1, 2:].any())
        np.testing.assert_array_equal(raw[0, :2, :6], 0)
        np.testing.assert_array_equal(raw[0, 3, :6], q[4]-q[0])
        self.assertFalse(np.array_equal(raw[0, 3, :6], q[4]-q[3]))
        np.testing.assert_array_equal(decode_joint_targets(raw[0], q[0], raw[0]*0, raw[0]*0)[0, :6], q[0])

    def test_converter_absence_nonnominal_timing_and_terminal_conflict(self):
        obj, row = episode()
        v, _, _ = audit_episode(obj, row)
        self.assertFalse(v.gripper[-1])
        policy = {"terminal_gripper": "next_source_record_binary"}
        obj["timestamps"] = list(range(obj["num_frames"]))
        reviewed, _, info = audit_episode(obj, row, policy)
        self.assertEqual(info["timestamp_candidates"], ["timestamps"])
        np.testing.assert_array_equal(v.joint, reviewed.joint)
        with self.assertRaisesRegex(ValueError, "Original terminal"):
            audit_episode(obj, row, {"terminal_gripper": "terminal_state_binary"})

    def test_gap_before_and_at_release_preserves_only_aligned_source_label(self):
        policy = {"terminal_gripper": "next_source_record_binary"}
        for label_at_gap in (0, 1):
            with self.subTest(label_at_gap=label_at_gap):
                obj, row = episode(n=9, gap=True)
                self.assertEqual(obj["proprios"]["gripper"][5], 1)
                obj["actions"]["semantic"][4][6] = label_at_gap
                v, _, report = audit_episode(obj, row, policy)
                gap = report["source_index_discontinuities"][0]
                self.assertFalse(gap["target_visible"])
                self.assertTrue(gap["gripper_label_eligible"])
                raw, mask = targets(obj, v, [3, 5])
                self.assertEqual(mask[0, :3, 6].tolist(), [True, True, False])
                self.assertEqual(raw[0, 1, 6], label_at_gap)
                self.assertFalse(mask[0, 1:, :6].any())
                self.assertTrue(mask[1, :4, 6].all())  # Includes terminal next-source label.
                self.assertFalse(mask[1, 3, :6].any())
                self.assertFalse(mask[1, 4:].any())
                provisional, _, _ = audit_episode(obj, row)
                self.assertFalse(provisional.gripper[4])

    def test_nonadjacent_target_and_invalid_anchor_do_not_create_supervision(self):
        policy = {"terminal_gripper": "next_source_record_binary"}
        obj, row = episode(n=9)
        obj["xr1_export"]["action_target_reference_indices"][3] += 1
        obj["proprios"]["joint_pos"][5][0] = float("nan")
        obj["actions"]["semantic"][-1][6] = float("inf")
        v, _, report = audit_episode(obj, row, policy)
        self.assertEqual(report["nonadjacent_action_target_frames"], [3])
        self.assertEqual(report["invalid_observation_frames"], [5])
        self.assertFalse(v.gripper[-1])
        raw, mask = targets(obj, v, [2, 5, 6])
        self.assertFalse(mask[0, 1:, :6].any())
        self.assertEqual(mask[0, :4, 6].tolist(), [True, False, True, True])
        self.assertFalse(mask[1].any())
        self.assertTrue(mask[2, :2, :7].all())
        self.assertFalse(mask[2, 2:].any())
        self.assertTrue(np.isfinite(raw).all())
        self.assertFalse(raw[~mask].any())

    def test_train_stats_population_constant_cell_and_terminal(self):
        from mibot.utils.doosan_action_contract import write_json

        obj, row = episode()
        v, _, _ = audit_episode(obj, row, {"terminal_gripper": "next_source_record_binary"})
        with tempfile.TemporaryDirectory() as work:
            output = Path(work)
            train = output / "train"
            train.mkdir()
            row["episode_json_sha256"] = write_json(train / "e.json", obj)
            plan = JointSchedule({"e.json": row}, np.zeros(2, dtype=np.int32))
            state = {"q01": np.zeros((1, 60)), "q99": np.ones((1, 60))}
            stats = compute_statistics(train, plan, v, state, output)
            self.assertEqual(stats["anchors"], 34)
            self.assertEqual(stats["terminal_gripper_supervision_per_horizon"], [0] + [1]*29)
            self.assertEqual(stats["cells"][0]["count"], 34)
            self.assertTrue(stats["cells"][1]["constant"])
            self.assertTrue(stats["cells"][1]["near_zero_scale"])
            self.assertEqual(stats["issues"], [])
            self.assertFalse(np.load(output / "std.npy")[:, 7:].any())

    def test_route_replacement_stops_on_nonidentical_reproduction(self):
        old = np.arange(8, dtype=np.int32)
        available = np.ones(8, dtype=bool)
        available[1] = available[7] = False
        groups = np.array(["task"] * 8)
        pools = dict(translation={"task": [1, 4]}, rotation={"task": [2, 5]}, quiet={"task": [3, 6]})
        selected = np.array([1, 2, 3])
        quotas = dict(natural=5, translation=1, rotation=1, quiet=1)
        candidate, roles, proposal = make_proposal(
            old, available, old, groups, pools, selected, quotas=quotas, reproduced_exact=True,
        )
        self.assertEqual(candidate[1], 4)
        np.testing.assert_array_equal(candidate[available], old[available])
        self.assertEqual(proposal["status"], "REVIEW_REQUIRED")
        self.assertEqual(proposal["proposals"][0]["route"], "translation")
        self.assertEqual(roles.tolist(), [0, 1, 2, 3, 0, 0, 0, 0])
        with self.assertRaisesRegex(RuntimeError, "no candidate generated"):
            make_proposal(old, available, old, groups, pools, selected, quotas=quotas, reproduced_exact=False)

    def test_schedule_review_requires_exact_hash_and_approval(self):
        expected = dict(schema=c.SCHEDULE_REVIEW_SCHEMA, candidate_sha256="b"*64,
                        qualification_sha256="c"*64, audit_sha256="d"*64, proposal_sha256="e"*64,
                        kind="invalid_positions_only")
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "review.json"
            c.exclusive_json(path, dict(expected, decision="pending", reason=""))
            with self.assertRaisesRegex(RuntimeError, "separately approved"):
                c.validate_schedule_review(path, "a"*64, expected)
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                c.validate_schedule_review(path, c.sha(path), expected)
            path.unlink()
            c.exclusive_json(path, dict(expected, decision="approved", reason="fixture review"))
            self.assertEqual(c.validate_schedule_review(path, c.sha(path), expected), "b"*64)
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                c.validate_schedule_review(path, c.sha(path), dict(expected, proposal_sha256="f"*64))

    def test_checkpoint_semantic_contract_and_receipt_rejection(self):
        good = action_contract()
        self.assertEqual(c.validate_action(good), good)
        with self.assertRaises(RuntimeError):
            c.validate_action(dict(good, representation="tcp_spatial_increment_legacy"))
        with self.assertRaises(ValueError):
            c.validate_action(dict(good, schedule_sha256="b" * 64))
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            receipt = root / "cpu_receipt.json"
            c.exclusive_json(receipt, dict(schema="xr1-tcp-expanded-cpu-receipt-v1"))
            c.write_sidecar(receipt)
            with self.assertRaisesRegex(RuntimeError, "wrong semantics"):
                c.verify_prepared(root)
            receipt.write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "Checksum mismatch"):
                c.verify_prepared(root)

    def test_legacy_deploy_guard_rejects_expanded_joint_checkpoint(self):
        legacy = {"module": {"model.action_output_layer.weight": "existing TCP state"}}
        reject_expanded_joint_checkpoint(legacy)
        with self.assertRaisesRegex(ValueError, "versioned joint evaluator"):
            reject_expanded_joint_checkpoint(dict(legacy, xr1_joint_expanded_v2=action_contract()))

    def test_converter_object_proof_and_tamper(self):
        def tree(items):
            raw = b"".join(mode + b" " + name.encode() + b"\0" + bytes.fromhex(oid) for mode, name, oid in items)
            digest = converter.git_hash("tree", raw)
            contents["objects/" + digest] = raw
            return digest

        contents = {name: b"fixture source lines\none\ntwo\n" for name in converter.FILES}
        docs = tree([(b"100644", Path(name).name, converter.git_hash("blob", contents[name]))
                     for name in converter.FILES if name.startswith("docs/")])
        script = converter.FILES[-1]
        oid = tree([(b"100644", Path(script).name, converter.git_hash("blob", contents[script]))])
        for name in ("convert", "doosan_forcevla_data"):
            oid = tree([(b"40000", name, oid)])
        root = tree([(b"40000", "docs", docs), (b"40000", "src", oid)])
        commit = f"tree {root}\n\nsynthetic converter fixture\n".encode()
        contents["objects/commit"] = commit
        commit_hash = converter.git_hash("commit", commit)
        with tempfile.TemporaryDirectory() as work, patch.object(converter, "CONVERTER_COMMIT", commit_hash):
            work = Path(work)
            for name, value in contents.items():
                target = work / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(value)
            files = {name: c.sha(work / name) for name in contents}
            source = work / "converter.json"
            c.exclusive_json(source, dict(schema=converter.SCHEMA, commit=commit_hash, files=files))
            checked = converter.verify(source, c.sha(source))
            self.assertEqual(checked["commit"], commit_hash)
            (work / script).write_bytes(b"tampered")
            files[script] = c.sha(work / script)
            source.unlink()
            c.exclusive_json(source, dict(schema=converter.SCHEMA, commit=commit_hash, files=files))
            with self.assertRaisesRegex(ValueError, "source blob differs"):
                converter.verify(source, c.sha(source))

    def test_workstation_import_checks_both_pins_and_archive_members(self):
        def pack(*, wrong_commit=False, wrong_blob=False, wrong_sha=False, extra=None):
            files = {name: b"source line\n" for name in converter.FILES}
            oid = ("a" * 40 if wrong_commit else converter.CONVERTER_COMMIT)
            files["commit.txt"] = f"commit {oid}\n".encode()
            files["git_tree.txt"] = "".join(
                f"100644 blob {converter.git_hash('blob', data)}\t{name}\n"
                for name, data in files.items() if name in converter.FILES
            ).encode()
            if wrong_blob:
                files[converter.FILES[0]] = b"changed source line\n"
            files["SHA256SUMS"] = "".join(
                f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in files.items()
            ).encode()
            if wrong_sha:
                files[converter.FILES[0]] = b"bad internal checksum\n"
            raw = io.BytesIO()
            with tarfile.open(fileobj=raw, mode="w:gz") as archive:
                for name, data in files.items():
                    info = tarfile.TarInfo("./" + name)
                    info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))
                if extra is not None:
                    archive.addfile(extra)
            return raw.getvalue()

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            archive, handoff = root / "export.tar.gz", root / "handoff.md"
            archive.write_bytes(pack())
            handoff.write_bytes(b"documentary source\n")
            output = root / "portable"
            with self.assertRaisesRegex(ValueError, "Unpinned workstation"):
                converter.import_workstation(archive, handoff, output)
            with patch.object(converter, "WORKSTATION_SHA", c.sha(archive)):
                with self.assertRaisesRegex(ValueError, "Unpinned historical handoff"):
                    converter.import_workstation(archive, handoff, output)
                with patch.object(converter, "HANDOFF_SHA", c.sha(handoff)):
                    checksum = converter.import_workstation(archive, handoff, output)
                    spec = converter.verify(output / "converter.json", checksum)
                    self.assertEqual(spec["provenance"], converter.WORKSTATION_PROVENANCE)
                    (output / converter.FILES[0]).write_bytes(b"tamper")
                    with self.assertRaisesRegex(ValueError, "Portable workstation evidence differs"):
                        converter.verify(output / "converter.json", checksum)

            cases = [
                (pack(wrong_commit=True), "Wrong listed converter commit"),
                (pack(wrong_blob=True), "Listed converter Git blobs differ"),
                (pack(wrong_sha=True), "Internal converter checksums differ"),
                (pack(extra=tarfile.TarInfo("../outside")), "Unexpected converter archive member"),
                (pack(extra=tarfile.TarInfo(converter.FILES[0])), "Duplicate converter archive member"),
            ]
            symlink = tarfile.TarInfo("shadow")
            symlink.type = tarfile.SYMTYPE
            symlink.linkname = converter.FILES[0]
            cases.append((pack(extra=symlink), "Unexpected converter archive member"))
            for raw, reason in cases:
                with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                    converter.workstation_members(raw)
