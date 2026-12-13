"""Reproduce the fixed controller-pose chain and check the measured population."""
import hashlib
import io
import tarfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

from mibot.utils import joint_fk_contract as c
from mibot.utils.doosan_action_contract import JOINT_ORDER, contained
from mibot.utils.doosan_fk import CalibratedChain, measured_fk_metrics, verify_calibration
from mibot.utils.doosan_joint_validity import episode_fields, read_episode
from mibot.utils.doosan_joint_metrics import rotvec_to_matrix
from mibot.utils.joint_expanded_audit import audit_episode

FK_ZIP = "XR1_M1013_FK_EVIDENCE_20261213_191731.zip"
FK_SHA = "99d8247e2c9c0a43a02e4524dbbff83a81166fd4b5d2b2bad0cae9b98fb951e7"
CONVERTER = "doosan_converter_29776c5_20261211.tar.gz"
CONVERTER_SHA = "809bb4c075936672c3fb199febd8acd74339b7c739d7e616dbb56bc048a3e4c5"
URDF = "robot_source/src/MyROS2/doosan-robot2/dsr_description2/urdf/m1013.urdf"
TOOL_PROFILE = "robot_source/src/MyROS2/doosan_teleop_data_tools/config/tool_profile_preflight.real.yaml"
p = c.parent


def rpy_matrix(rpy):
    """URDF fixed-axis XYZ convention: Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    roll, pitch, yaw = np.asarray(rpy, dtype=np.float64)
    return (rotvec_to_matrix([0., 0., yaw]) @ rotvec_to_matrix([0., pitch, 0.])
            @ rotvec_to_matrix([roll, 0., 0.]))


def mean_rotation(rotations):
    """Chordal L2 mean in SO(3), equivalent to the prior SciPy Rotation.mean."""
    rotations = np.asarray(rotations, dtype=np.float64)
    p.require(rotations.ndim == 3 and rotations.shape[1:] == (3, 3) and len(rotations)
              and np.isfinite(rotations).all(), "Invalid mean rotation population")
    u, _, vh = np.linalg.svd(rotations.mean(axis=0))
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vh)
    return u @ correction @ vh


def transforms(xyz, rotvec):
    poses = np.broadcast_to(np.eye(4), (len(xyz), 4, 4)).copy()
    poses[:, :3, 3] = xyz
    poses[:, :3, :3] = rotvec_to_matrix(rotvec)
    return poses


def nominal_frames(raw):
    root = ET.fromstring(raw)
    frames, rounding = [], []
    for i, name in enumerate([f"joint_{i}" for i in range(1, 7)] + ["joint_6-tool0"]):
        node = root.find(f"joint[@name='{name}']")
        upstream = "base_link" if i == 0 else f"link_{i}"
        downstream = f"link_{i+1}" if i < 6 else "tool0"
        p.require(node.find("parent").get("link") == upstream and node.find("child").get("link") == downstream,
                  "Unexpected M1013 parent/child frames")
        if i < 6:
            p.require(node.find("axis").get("xyz").split() == ["0", "0", "1"], "Unexpected revolute axis")
        origin = node.find("origin")
        xyz = np.fromstring(origin.get("xyz"), sep=" ")
        rpy = np.fromstring(origin.get("rpy"), sep=" ")
        exact = np.round(rpy / (np.pi / 2)) * (np.pi / 2)
        p.require(np.abs(exact - rpy).max() < .00021, "Unexpected URDF rounding delta")
        pose = np.eye(4)
        pose[:3, 3] = xyz
        pose[:3, :3] = rpy_matrix(exact)
        frames.append(pose.tolist())
        rounding.append(dict(joint=name, original=rpy.tolist(), corrected=exact.tolist(), xyz=xyz.tolist()))
    return frames, rounding


def build_calibration(handoff, out):
    """The reviewed input archives are read without extracting arbitrary members."""
    provenance_dir = out / "provenance"
    provenance_dir.mkdir()
    p.require(p.sha(handoff / FK_ZIP) == FK_SHA and p.sha(handoff / CONVERTER) == CONVERTER_SHA,
              "Supplied evidence archive checksum drift")
    with zipfile.ZipFile(handoff / FK_ZIP) as archive:
        manifest = dict(line.split("  ", 1)[::-1] for line in archive.read("SHA256SUMS").decode().splitlines())

        def verified(name):
            blob = archive.read(name)
            p.require(hashlib.sha256(blob).hexdigest() == manifest[name], f"FK archive member drift: {name}")
            return blob

        import json
        meta = json.loads(verified("EVIDENCE.json"))
        p.require(meta["sealed_test_opened"] is False, "Supplied measured selection scope changed")
        raw = verified(URDF)
        (provenance_dir / "m1013.urdf").write_bytes(raw)
        (provenance_dir / "tool_profile.yaml").write_bytes(verified(TOOL_PROFILE))
        samples = {}
        for record in meta["measured_observations"]:
            split, episode = record["split"], record["episode"]
            p.require(split in ("train", "val") and (split, episode) not in samples, "Duplicate or invalid FK sample source")
            with np.load(io.BytesIO(verified(record["archive_path"])), allow_pickle=False) as arrays:
                f, q, xyz, rv = (arrays[name] for name in ("frame_index", "q_rad", "tcp_xyz_m", "tcp_rotvec_rad"))
            p.require(len(f) == record["samples"] == 32 and len(np.unique(f)) == len(f), "Sample inventory drift")
            samples[split, episode] = record, f, q, xyz, rv

    with tarfile.open(handoff / CONVERTER, "r:gz") as archive:
        for name in ("docs/doosan_force_proprio_semantics_v1.md",
                     "src/doosan_forcevla_data/convert/doosan_processed_to_xr1_json.py"):
            (provenance_dir / Path(name).name).write_bytes(archive.extractfile("./" + name).read())
    frames, rounding = nominal_frames(raw)
    chain = dict(base=np.eye(4).tolist(), joint_frames=frames[:6], flange=frames[6], tool=np.eye(4).tolist(),
                 axes=[[0, 0, 1]] * 6, signs=[1] * 6, zero_angles=[0] * 6)
    train = [row for (split, _), row in samples.items() if split == "train"]
    train_q = np.concatenate([row[2] for row in train])
    train_measured = np.concatenate([transforms(row[3], row[4]) for row in train])
    p.require(len(train_q) == 8160 and sum(len(r[1]) for k, r in samples.items() if k[0] == "val") == 1088,
              "Frozen sampled train/val counts changed")
    relative = np.linalg.inv(CalibratedChain(**chain)(train_q)) @ train_measured
    t = np.median(relative[:, :3, 3], axis=0)
    r = mean_rotation(relative[:, :3, :3])
    tool = np.eye(4)
    tool[:3, 3], tool[:3, :3] = [.142, 0, 0], [[0, 0, 1], [0, -1, 0], [1, 0, 0]]
    p.require(np.abs(t - tool[:3, 3]).max() < 1e-6 and np.abs(r - tool[:3, :3]).max() < 1e-6,
              "Train-only tool inference does not reproduce the frozen transform")
    chain["tool"] = tool.tolist()
    sample_ids = {f"{split}/{episode}": row[1].tolist() for (split, episode), row in samples.items()}
    p.exclusive_json(provenance_dir / "rounding.json", rounding)
    p.exclusive_json(provenance_dir / "kinematic_model.json", dict(
        archive_sha256=FK_SHA, original_urdf_sha256=p.sha(provenance_dir / "m1013.urdf"),
        rounding_record_sha256=p.sha(provenance_dir / "rounding.json"), urdf_member=URDF))
    p.exclusive_json(provenance_dir / "base_transform.json", dict(
        root="base_link", transform=chain["base"], separate_branch="base_link-base"))
    p.exclusive_json(provenance_dir / "flange_tool_tcp.json", dict(
        fit_split="train", train_pairs=len(train_q),
        raw_median_translation_m=t.tolist(), raw_mean_rotation=r.tolist(), fixed_tool=chain["tool"],
        selected_train_frames={key: ids for key, ids in sample_ids.items() if key.startswith("train/")},
        tool_profile_sha256=p.sha(provenance_dir / "tool_profile.yaml"), numeric_registration_confirmed=False))
    p.exclusive_json(provenance_dir / "joint_conventions.json", dict(
        order=list(JOINT_ORDER), units="rad", axes=chain["axes"], signs=chain["signs"], offsets=chain["zero_angles"]))
    p.exclusive_json(provenance_dir / "synchronization.json", dict(
        archive_sha256=CONVERTER_SHA, measured_archive_sha256=FK_SHA, identities=sample_ids,
        converter_source_sha256=p.sha(provenance_dir / "doosan_processed_to_xr1_json.py"),
        semantics_sha256=p.sha(provenance_dir / "doosan_force_proprio_semantics_v1.md"),
        convention="controller ZYZ Rz(A) Ry(B) Rz(C), base-frame xyz, q and TCP from same controller record"))
    p.exclusive_json(provenance_dir / "acceptance_tolerances.json", c.TOLERANCES)
    keys = ("kinematic_model", "base_transform", "flange_tool_tcp", "joint_conventions",
            "synchronization", "acceptance_tolerances")
    calibration = out / "calibration.json"
    p.exclusive_json(calibration, dict(
        schema="xr1_m1013_fk_calibration_v1", robot="Doosan M1013", joint_order=list(JOINT_ORDER),
        angle_unit="rad", translation_unit="m", measurement_frame="registered_measured_tcp",
        qualification_scope="controller_pose_reconstruction", tool_numeric_registration_independently_confirmed=False,
        provenance={key: dict(path=f"provenance/{key}.json", sha256=p.sha(provenance_dir / f"{key}.json"))
                    for key in keys}, tolerances=c.TOLERANCES, chain=chain))
    p.write_sidecar(calibration)
    _, verified_chain = verify_calibration(calibration, p.sha(calibration))
    return verified_chain, samples


def prefix_anchors(validity, n, horizon):
    window = np.lib.stride_tricks.sliding_window_view(validity.joint[:-1], horizon)
    return np.flatnonzero(validity.observation[:n-horizon] & window.all(axis=1))


def population(out, chain, samples, train, val, plan, validity, val_inventory, policy):
    from tools.qualify_doosan_fk import qualify

    sample_q, sample_tcp, splits, identities = [], [], [], []
    error_inputs = {"train": [[], []], "val": [[], []]}
    endpoint_counts = {"train": {h: 0 for h in c.HORIZONS}, "val": {h: 0 for h in (3, 5, 8, 30)}}
    scale_position = {h: [] for h in c.HORIZONS}
    scale_rotation = {h: [] for h in c.HORIZONS}
    scale_identities = {h: hashlib.sha256() for h in c.HORIZONS}
    coverage = {"train": {}, "val": {}}
    quiet = None
    roots = {"train": train, "val": val}
    p.require(val.name == "val" and train.name == "train" and len(plan.records) == 255 and len(val_inventory) == 34,
              "Unexpected train/val populations")
    p.require({x.relative_to(val).as_posix() for x in val.rglob("*.json")} == set(val_inventory),
              "Frozen validation population differs")
    for split, names in (("train", plan.records), ("val", val_inventory)):
        for name in names:
            root = roots[split]
            evidence, frames, sq, xyz, rv = samples.pop((split, name))
            path = contained(root, name)
            expected = plan.records[name]["episode_json_sha256"] if split == "train" else val_inventory[name]
            p.require(expected == evidence["episode_sha256"] == p.sha(path), f"Measured data changed: {name}")
            if split == "train":
                record = plan.records[name]
                obj, local = read_episode(root, record), validity.slice(record)
            else:
                obj = p.read(path)
                record = dict(relative_episode=name, num_frames=obj["num_frames"], global_offset=0)
                local, _, _ = audit_episode(obj, record, policy, diagnostics=False)
            q, _, tcp, angles, _, _ = episode_fields(obj)
            p.require(all(np.array_equal(a, b[frames]) for a, b in ((sq, q), (xyz, tcp), (rv, angles))),
                      f"Sampled evidence differs from controller rows: {name}")
            sample_q.append(sq)
            sample_tcp.append(transforms(xyz, rv))
            splits.extend([split] * len(frames))
            identities.extend(f"{split}/{name}:{i}" for i in frames)
            finite = np.isfinite(np.column_stack((q, tcp, angles))).all(1)
            p.require(not (local.observation & ~finite).any(), f"Valid observation lacks measured pose: {name}")
            measured = transforms(tcp[finite], angles[finite])
            error_inputs[split][0].append(q[finite])
            error_inputs[split][1].append(measured)
            coverage[split][name] = dict(rows=len(q), finite=int(finite.sum()), sha256=expected, endpoints={})
            # Compute fixed-chain poses once per episode for all scale horizons.
            if split == "train":
                poses = np.zeros((len(q), 4, 4))
                poses[finite] = chain(q[finite])
            for h in endpoint_counts[split]:
                anchors = prefix_anchors(local, len(q), h)
                ends = anchors + h
                p.require(finite[anchors].all() and finite[ends].all(), f"Missing controller endpoint: {name}/{h}")
                endpoint_counts[split][h] += len(anchors)
                coverage[split][name]["endpoints"][h] = len(anchors)
                if split == "train":
                    d = poses[ends] - poses[anchors]
                    scale_position[h].append(np.linalg.norm(d[:, :3, 3], axis=1))
                    scale_rotation[h].append(np.linalg.norm(d[:, :3, :3], axis=(1, 2)) / np.sqrt(2))
                    scale_identities[h].update((record["global_offset"] + anchors).astype("<i8").tobytes())
                    if quiet is None and h == 8:
                        quiet_rows = anchors[np.all(
                            q[anchors[:, None] + np.arange(1, h + 1)] == q[anchors, None, :], axis=(1, 2))]
                        if len(quiet_rows):
                            quiet = dict(episode=name, frame=int(quiet_rows[0]))
    p.require(not samples and quiet is not None, "Missing sampled episode or qualifying quiet train fixture")
    measurement_array = out / "sampled_measured.npz"
    with measurement_array.open("xb") as file:
        np.savez_compressed(file, q_rad=np.concatenate(sample_q), tcp_transform=np.concatenate(sample_tcp),
                            split=np.array(splits), observation_id=np.array(identities))
    manifest = out / "measured_manifest.json"
    sync = out / "provenance/synchronization.json"
    p.exclusive_json(manifest, dict(schema="xr1_synchronized_measured_fk_v1",
                     synchronized_same_controller_records=True, approved_observation_selection="pinned_fk_archive",
                     provenance=dict(path="provenance/synchronization.json", sha256=p.sha(sync)),
                     path=measurement_array.name, sha256=p.sha(measurement_array)))
    calibration = out / "calibration.json"
    result = out / "measured_fk_qualification.json"
    p.require(qualify(calibration, p.sha(calibration), manifest, p.sha(manifest), result) == 0,
              "Sampled measured pose gate failed")
    full = {split: measured_fk_metrics(chain, np.concatenate(arrays[0]), np.concatenate(arrays[1]), c.TOLERANCES)
            for split, arrays in error_inputs.items()}
    passed = all(row["passed"] for row in full.values())
    p.exclusive_json(out / "coverage.json", dict(
        status="PASS" if passed else "FAIL", episode_counts={k: len(v) for k, v in coverage.items()},
        episode_coverage=coverage, endpoints=endpoint_counts, full_measured_pose=full,
        calibration_sha256=p.sha(calibration), tolerances=c.TOLERANCES,
        validation_used_for_fixed_chain_consistency=True))
    p.require(passed, "Full measured controller population gate failed")
    position = [float(np.quantile(np.concatenate(scale_position[h]), .75)) for h in c.HORIZONS]
    orientation = [float(np.quantile(np.concatenate(scale_rotation[h]), .75)) for h in c.HORIZONS]
    scales = dict(horizons=list(c.HORIZONS), train_only=True, quantile=.75, raw_position=position,
                  raw_orientation=orientation, position=[max(x, 1e-4) for x in position],
                  orientation=[max(x, 1e-3) for x in orientation], position_floor=1e-4, orientation_floor=1e-3,
                  population_counts=endpoint_counts["train"],
                  natural_anchor_sha256={h: d.hexdigest() for h, d in scale_identities.items()},
                  penalty="sqrt(1+z)-1", reduction="equal_position_orientation_then_equal_nonempty_horizons",
                  quiet_fixture=quiet)
    p.exclusive_json(out / "fk_scales.json", scales)
    return scales
