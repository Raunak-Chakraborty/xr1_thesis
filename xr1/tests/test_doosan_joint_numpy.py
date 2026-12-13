"""Pure NumPy synthetic checks for the joint experiment."""
import subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from mibot.utils.doosan_action_contract import (
    ACTION_EPS, BASE_COMMIT, JOINT, JOINT_ORDER, LANGUAGE, RELEASED_BASE, TCP, ActionContract,
    canonical_json, file_sha, sha256, validate_action_contract, write_json,
)
from mibot.utils.doosan_checkpoint_dispatch import RECEIPT_SCHEMA, dispatch_checkpoint, validate_joint_resume
from mibot.utils.doosan_fk import CalibratedChain, measured_fk_metrics
from mibot.utils.doosan_joint_action import (
    PopulationMoments, build_observation_relative_targets, decode_joint_targets, normalize_joint_targets,
    reanchor_joint_prefix,
)
from mibot.utils.doosan_joint_metrics import (
    cumulative_tcp_endpoints, derivative_diagnostics, joint_metrics, joint_oracle, paired_episode_bootstrap,
    rotation_distance, rotvec_to_matrix,
)
from mibot.utils.doosan_joint_validity import (
    NOMINAL_PERIOD, Reason, audit_episode, load_reviewed_policy, read_episode, scheduled_coverage,
)
from tools.evaluate_joint_relative import GENERATION_MASK, INPUT_HASH_FIELDS, generate_verified_window, verify_workstation_kit
from tools.xr1_joint_health import proposed_prefix_histogram

REPO = Path(__file__).resolve().parents[2]


def contract():
    return ActionContract(*[str(i) * 64 for i in range(1, 6)]).to_dict()


def sequence(n=37):
    q = 6 + np.arange(n)[:, None] ** 2 * np.arange(1, 7)[None, :] / 1024
    grip = np.r_[np.zeros(n - 1), 1.]
    return q, grip


def normalizers():
    mean = np.zeros((30, 60), dtype="<f4")
    std = np.zeros_like(mean)
    mean[:, :7] = np.arange(30)[:, None] / 30
    std[:, :7] = 1 + np.arange(30)[:, None] / 40
    return mean, std


def test_semantic_contract_rejects_units_order_index_absence_and_bad_digest():
    value = contract()
    assert validate_action_contract(value).to_dict() == value
    for changes in ({"joint_unit": "deg"}, {"joint_order": list(reversed(JOINT_ORDER))},
                    {"representation": TCP}, {"target_index": "q[t+j+1]-q[t+j]"},
                    {"reference": "normalized_q"}, {"stats_sha256": "x"}):
        with pytest.raises(ValueError):
            validate_action_contract({**value, **changes})
    with pytest.raises(ValueError):
        validate_action_contract(None)
    with pytest.raises(ValueError):
        validate_action_contract(value, {**value, "stats_sha256": "b" * 64})


def test_target_raw_reference_all_channels_first_last_oracle_roundtrip():
    q, grip = sequence()
    obs = np.ones(len(q), bool)
    joint = obs.copy()
    gripper = obs.copy()
    labels = np.r_[grip[1:], 0.]
    frame = 2
    raw, mask = build_observation_relative_targets(q, labels, np.array([frame]), obs, joint, gripper, len(q) - 1)
    raw, mask = raw[0], mask[0]
    oracle, oracle_mask, _ = joint_oracle(q, grip, frame, obs, joint, gripper)
    np.testing.assert_array_equal(raw, oracle)
    np.testing.assert_array_equal(mask, oracle_mask)
    np.testing.assert_array_equal(raw[0, :6], q[3] - q[2])
    np.testing.assert_array_equal(raw[-1, :6], q[32] - q[2])
    assert not np.allclose(raw[-1, :6], q[32] - q[31])
    mean, std = normalizers()
    normalized = normalize_joint_targets(raw, mask, mean, std)
    np.testing.assert_allclose(decode_joint_targets(normalized, q[frame], mean, std)[:, :6], q[3:33], atol=1e-6)
    with pytest.raises(ValueError):
        decode_joint_targets(normalized, np.r_[q[frame, :5], np.nan], mean, std)
    with pytest.raises(ValueError):
        decode_joint_targets(normalized, np.r_[q[frame], 0], mean, std)


def test_invalid_transition_stops_joints_only_and_preserves_release_padding():
    q, grip = sequence(8)
    obs, transition, gripper = np.ones((3, len(q)), dtype=bool)
    transition[2] = False
    q[2] = np.nan
    transition[1] = False
    obs[2] = False
    gripper[4] = False
    labels = np.r_[grip[1:], np.inf]
    raw, mask = build_observation_relative_targets(q, labels, np.array([0, 2, 6, 7]), obs, transition, gripper, 7)
    assert mask[0, :1, :6].all() and not mask[0, 1:, :6].any()
    assert mask[0, 6, 6] and raw[0, 6, 6] == 1
    assert not mask[0, 4, 6]
    assert not mask[1].any() and not mask[3].any()
    assert mask[2, 0, :7].all() and not mask[2, 1:].any()
    mean, std = normalizers()
    marked = raw.copy()
    marked[~mask] = np.nan
    marked[..., 59] = np.inf
    output = normalize_joint_targets(marked, mask, mean, std)
    assert np.isfinite(output).all() and not output[~mask].any()
    np.testing.assert_array_equal(output, normalize_joint_targets(raw, mask, mean, std))


def test_stats_stable_masked_population_and_zero_count():
    rng = np.random.default_rng(42)
    raw = 1_000_000 + rng.uniform(-.01, .01, size=(65, 30, 7))
    valid = rng.random(raw.shape) > .3
    dirty = np.where(valid, raw, np.nan)
    moments = PopulationMoments()
    for x, mask in zip(np.array_split(dirty, 4), np.array_split(valid, 4), strict=True):
        moments.update(x, mask)
    mu, sigma = moments.finalize()
    for ix in np.ndindex(30, 7):
        values = [raw[i, ix[0], ix[1]] for i in range(len(raw)) if valid[i, ix[0], ix[1]]]
        assert moments.count[ix] == len(values)
        assert np.isclose(mu[ix], np.mean(values), atol=5 * np.spacing(mu[ix]), rtol=0)
        assert np.isclose(sigma[ix], np.std(values), atol=3e-10, rtol=0)
    with pytest.raises(ValueError, match="Zero-count"):
        PopulationMoments().finalize()


def test_prefix_transport_row_stats_gripper_and_period():
    q, _ = sequence()
    mean, std = normalizers()
    prediction = np.tile(np.r_[np.array([.1, .2, .3, -.4, -.5, -.6]), .7, np.zeros(53)], (30, 1))
    valid = np.ones_like(prediction, dtype=bool)
    transport = reanchor_joint_prefix(prediction, q[0], q[2], 2, 4, mean, std, old_valid=valid,
                                      old_period=NOMINAL_PERIOD, new_period=NOMINAL_PERIOD)
    old = decode_joint_targets(prediction, q[0], mean, std)[2:6]
    np.testing.assert_allclose(transport[:, :7] * (std[:4, :7] + ACTION_EPS) + mean[:4, :7]
                               + np.r_[q[2], 0], old, atol=1e-7)
    assert not np.allclose(transport[:, :7], prediction[2:6, :7])
    valid[3, 5] = False
    for new_period in (NOMINAL_PERIOD, 0.04):
        with pytest.raises(ValueError):
            reanchor_joint_prefix(prediction, q[0], q[2], 2, 4, mean, std, old_valid=valid,
                                  old_period=NOMINAL_PERIOD, new_period=new_period)


def audit_fixture():
    n = 8
    q, grip = sequence(n)
    xyz = np.c_[np.arange(n) * 0.00041, np.zeros((n, 2))]
    qdot = np.repeat(np.arange(6)[None, :], n, axis=0).astype(float)
    labels = np.zeros((n, 7))
    labels[:-1, :3], labels[:-1, 6] = np.diff(xyz, axis=0), grip[1:]
    labels[3, 0] += .003
    episode = {"num_frames": n, "time": "episode ID, not per-frame time", "proprios": {
        "joint_pos": q.tolist(), "joint_vel": qdot.tolist(), "gripper": grip.tolist(),
        "tcp_pos": xyz.tolist(), "tcp_rotvec": np.zeros_like(xyz).tolist(),
    }, "actions": {"semantic": labels.tolist()}}
    record = {"relative_episode": "fixture/episode.json", "num_frames": n, "global_offset": 0,
              "first_keep": 1, "end_exclusive": 8, "release_frame": 6,
              "invalid_action_indices": [3, 7], "max_pose_label_mismatch_mm": 4.0,
              "episode_json_sha256": sha256(canonical_json(episode))}
    policy = {"timing": {"kind": "verified_nominal_only"}, "max_step_delta_rad": .2,
              "tcp_label_xyz_residual_m": .001, "tcp_label_rotation_residual_rad": .01,
              "nominal_period_seconds": NOMINAL_PERIOD}
    return episode, record, policy


def test_audit_unresolved_evidence_qualified_tcp_only_counts():
    episode, record, policy = audit_fixture()
    validity, anomalies, report = audit_episode(episode, record, policy)
    assert len(anomalies) == 1 and anomalies[0]["classification"] == "unresolved"
    assert anomalies[0]["original_episode_max_pose_label_mismatch_mm"] == 4.0
    assert anomalies[0]["xyz_residual_m"][0] == pytest.approx(.003)
    assert report["qdot_residual_rad_s"] is None and report["timestamp_fields_seen"]["time"]["shape"] == []
    plan = SimpleNamespace(records={record["relative_episode"]: record}, indices=np.array([1, 2, 3, 3, 5]))
    coverage = scheduled_coverage(plan, validity, anomalies)
    assert coverage["unusable_draws"] == 2 and coverage["historical_affected_draws"] == 4
    assert coverage["failures"][0]["schedule_position"] == 2
    assert validity.reasons[3] & int(Reason.UNRESOLVED_HISTORICAL_ANOMALY)
    assert validity.gripper[3] and validity.segment[4] == 1
    policy["historical_findings"] = [{"relative_episode": record["relative_episode"], "frame": 3,
                                    "classification": "tcp_label_only", "basis": "synthetic independent finding"}]
    validity, anomalies, _ = audit_episode(episode, record, policy)
    assert validity.joint[3] and anomalies[0]["classification"] == "confirmed_tcp_label_only"
    assert scheduled_coverage(plan, validity, anomalies)["unusable_draws"] == 0


def test_timing_absence_duplicates_alignment_and_provenance_failure(tmp_path):
    episode, record, policy = audit_fixture()
    with pytest.raises(ValueError, match="converter/controller"):
        manifest = tmp_path / "policy.json"
        write_json(manifest, policy)
        load_reviewed_policy(manifest, file_sha(manifest))
    episode["timestamps"] = [0., .03, .06, .06, .12, .15, .18, .21]
    with pytest.raises(ValueError, match="timestamp candidate"):
        audit_episode(episode, record, policy)
    policy["qdot_residual_rad_s"] = 100
    policy["timing"] = {"kind": "controller_per_frame_seconds", "timestamp_key": "timestamps", "max_gap_seconds": .04}
    validity, _, report = audit_episode(episode, record, policy)
    assert report["duplicate_timestamp_count"] == 1 and report["gap_count"] == 1
    assert not validity.joint[2] and not validity.joint[3]
    assert report["qdot_residual_rad_s"]["count"] == 30
    policy["timing"]["controller_record_index_key"] = "record_ids"
    policy["timing"]["controller_record_index_stride"] = 1
    with pytest.raises(ValueError, match="controller record IDs"):
        audit_episode(episode, record, policy)


def test_allowlisted_hash_and_escape_rejection(tmp_path):
    episode, record, _ = audit_fixture()
    train = tmp_path / "train"
    path = train / record["relative_episode"]
    path.parent.mkdir(parents=True)
    path.write_bytes(canonical_json(episode))
    assert read_episode(train, record) == episode
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="identity mismatch"):
        read_episode(train, record)
    with pytest.raises(ValueError, match="Invalid relative path"):
        read_episode(train, {**record, "relative_episode": "../outside.json"})


def test_dispatch_rejects_cross_semantics_before_any_loader(tmp_path):
    payload = tmp_path / "opaque_same_shape"
    payload.write_bytes(b"same opaque tensors")
    legacy, joint = Mock(return_value="unchanged"), Mock(return_value="joint")
    identity = {"action_contract": contract(), "baseline_commit": BASE_COMMIT, "source_commit": "a" * 40,
                "language_sha256": LANGUAGE, "released_base_sha256": RELEASED_BASE,
                **{k: "3" * 64 for k in ("effective_config_sha256", "experiment_sha256",
                                         "routing_sha256", "optimizer_qualification_sha256")}}
    receipt = tmp_path / "joint.json"
    h = write_json(receipt, {"schema": RECEIPT_SCHEMA, "representation": JOINT,
                            "identity": identity, "action_contract": contract(), "checkpoint_sha256": file_sha(payload)})
    with pytest.raises(ValueError, match="representation"):
        dispatch_checkpoint(payload, representation=TCP, receipt_path=receipt, approved_receipt_sha256=h, legacy_loader=legacy)
    legacy.assert_not_called()
    assert dispatch_checkpoint(payload, representation=JOINT, receipt_path=receipt, approved_receipt_sha256=h,
                               joint_loader=joint) == "joint"
    legacy_receipt = tmp_path / "tcp.json"
    digest = write_json(legacy_receipt, {"schema": RECEIPT_SCHEMA, "representation": TCP,
                                         "historical_provenance": "verified_job6271818_tcp",
                                         "checkpoint_sha256": file_sha(payload)})
    assert dispatch_checkpoint(payload, representation=TCP, receipt_path=legacy_receipt,
                               approved_receipt_sha256=digest, legacy_loader=legacy) == "unchanged"
    legacy.assert_called_once_with(payload)
    with pytest.raises(ValueError, match="representation"):
        dispatch_checkpoint(payload, representation=JOINT, receipt_path=legacy_receipt,
                            approved_receipt_sha256=digest, joint_loader=joint)
    with pytest.raises(ValueError, match="SHA256"):
        dispatch_checkpoint(payload, representation=JOINT, receipt_path=receipt, approved_receipt_sha256="0" * 64)
    with pytest.raises(ValueError, match="resume is pending"):
        validate_joint_resume()


def test_joint_gripper_derivatives_and_bootstrap():
    q, grip = sequence(31)
    valid = np.ones(31, dtype=bool)
    raw, mask, _ = joint_oracle(q, grip, 0, valid, valid, valid)
    pred = np.concatenate((q[1:], grip[1:, None]), axis=1)
    pred[5, 6] = 1
    m = joint_metrics(pred[None], q[:1], raw[None], mask[None], [True])
    assert m["endpoint_horizons"]["30"]["joint"]["mae_rad"] == [0] * 6
    assert m["held_target_prefix"]["joint"]["count_per_joint"] == [29] * 6
    assert m["gripper"]["false_open_rows"] == 1 and m["gripper"]["first_release_recalled"] == 1
    assert m["gripper"]["early_open_windows"] == 1
    time = np.arange(31, dtype=float) * .03
    diag = derivative_diagnostics(q, q, time, np.ones_like(q, bool), qualified_max_gap_seconds=.04)
    assert diag["jerk_rad_s3"]["count_per_joint"] == [28] * 6
    assert diag["acceleration_rad_s2"]["mae"] == [0] * 6
    assert derivative_diagnostics(q, q, None, None, qualified_max_gap_seconds=None)["status"].startswith("unavailable")
    boot = paired_episode_bootstrap([1, 2, 4], [2, 3, 5], ["a", "a", "b"], replicates=32)
    assert boot["ci95"] == [-1, -1] and boot["episodes"] == 2


def test_left_composition_internal_hole_and_synthetic_fk():
    deltas = np.zeros((30, 6))
    deltas[0, 3], deltas[1, 4] = .3, .7
    mask = np.ones_like(deltas, dtype=bool)
    mask[2, 4] = False
    deltas[2] = np.nan
    poses, valid = cumulative_tcp_endpoints(np.zeros(3), np.eye(3), deltas, mask)
    expected = rotvec_to_matrix([0, .7, 0]) @ rotvec_to_matrix([.3, 0, 0])
    np.testing.assert_allclose(poses[1, :3, :3], expected)
    assert rotation_distance(poses[1, :3, :3], expected) == pytest.approx(0, abs=1e-12)
    assert valid.sum() == 2 and np.isnan(poses[2:]).all()
    base = np.eye(4)
    tool = base.copy()
    tool[0, 3] = 1
    chain = CalibratedChain(base, np.repeat(base[None], 6, axis=0), np.tile([0, 0, 1.], (6, 1)),
                            np.ones(6), np.zeros(6), base, tool)
    q = np.r_[[[np.pi / 2, 0, 0, 0, 0, 0]]]
    expected = np.eye(4)[None]
    expected[0, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    expected[0, :3, 3] = [0, 1, 0]
    np.testing.assert_allclose(chain(q), expected, atol=1e-12)
    tol = {"position_m": .001, "orientation_rad": .001}
    assert measured_fk_metrics(chain, q, expected, tol)["passed"]
    expected[0, 0, 3] += .1
    assert not measured_fk_metrics(chain, q, expected, tol)["passed"]


def test_archive_seed_and_baseline_epsilon_source():
    assert proposed_prefix_histogram(64) == Counter({0: 29, 1: 6, 2: 6, 3: 4, 4: 7, 5: 8, 6: 4})
    assert proposed_prefix_histogram(40000) == Counter({0: 20160, 1: 3309, 2: 3363, 3: 3274, 4: 3318, 5: 3313, 6: 3263})
    text = (REPO / "xr1/mibot/utils/io.py").read_text()
    assert f"ACTION_EPS = {ACTION_EPS:.0e}".replace("e-0", "e-") in text
    assert "(action - mean) / (std + ACTION_EPS)" in text


def test_unqualified_evaluation_and_shells_fail_closed(tmp_path):
    path = tmp_path / "unknown_kit.json"
    digest = write_json(path, {"schema": "unknown"})
    with pytest.raises(ValueError, match="reviewed real VAL476"):
        verify_workstation_kit(path, digest)
    root = REPO / "xr1/experiments" / JOINT
    for script in ("prepare_joint_cpu.sbatch", "train_joint.sbatch"):
        result = subprocess.run(["bash", str(root / script)], env={}, capture_output=True, check=False)
        assert result.returncode != 0 and b"SLURM_JOB_ID" in result.stderr


def test_generation_boundary_uses_frozen_observations_only():
    fingerprints = {key: sha256(key.encode()) for key in INPUT_HASH_FIELDS}
    row = {**fingerprints, "prefix_length": 0, "noise_seed": 71}
    inputs = {"action": np.zeros((1, 30, 60)), "action_mask": np.array([GENERATION_MASK]),
              "prefix_length": 0, "input_ids": np.arange(10)[None]}
    generator = Mock(return_value="forecast")
    assert generate_verified_window(row, inputs, lambda *_: fingerprints, generator) == "forecast"
    generator.reset_mock()
    changed = inputs["action_mask"].copy()
    changed[0, 3, 0] = 0
    with pytest.raises(ValueError, match="observation-only"):
        generate_verified_window(row, {**inputs, "action_mask": changed}, lambda *_: fingerprints, generator)
    with pytest.raises(ValueError, match="Target-side"):
        generate_verified_window(row, {**inputs, "vlm_action_mask": changed}, lambda *_: fingerprints, generator)
    with pytest.raises(ValueError, match="fingerprints"):
        generate_verified_window(row, inputs, lambda *_: {}, generator)
    generator.assert_not_called()
