#!/usr/bin/env python3
"""Measure saved VAL476 predictions against recorded controller TCP endpoints."""
import argparse
import hashlib
import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from mibot.utils import joint_fk_contract as c
from mibot.utils.doosan_action_contract import contained
from mibot.utils.doosan_fk import measured_fk_metrics, verify_calibration
from mibot.utils.doosan_joint_metrics import (
    cumulative_tcp_endpoints, gripper_metrics, paired_episode_bootstrap, pose_errors, rotvec_to_matrix,
)

p = c.parent
HORIZONS = (3, 5, 8, 30)
REFERENCE_ARRAYS = Path(
    "/mnt/robotics_ssd/ktt_rc_robotics_thesis/xr1_offline_evaluation/job6271818_v1/reference476.npz")
ARRAYS_SHA = "7b91ae673eeae041069a30086c02e18642c60715b0ea2764e93d12639cdc1381"
HISTORICAL_SHA = "3269ddd4fe20fd365fbc3539b773cd6a47c7b13dba2395cc11d6ed397d2c2805"
OBSERVATION_SHA = "c60e2b680132bc45fdacf8db9afeef337496296435589856ba58bb550ba2ce38"
HISTORICAL_CHECKPOINTS = {
    "joint-004000": "2a963bff39acb33b3b6aa70931cab33b4c960a9d6f31ff202046ad53eb32c267",
    "joint-008000": "c849d9491688e5484bded8c6e587f320721a37872b1f914a6b4233b6278a410b",
    "joint-012000": c.PARENT_SHA,
    "joint-016000": "acaa300576b74fa55b5eacdeaf71f93db2975206ac9b7bd3215bca51aa7ab0f6",
    "joint-020000": "d32fe2da28861a4410107545dc643a9c6000caf3e95d8e720e846d0de1da906f",
    "joint-024000": "d13d3b516458db5e0a954b3ef011c4926d67f72275ae726407cf627326222c16",
    "joint-028000": "83af12476d4ff80f39195d8ec2227c249c4a44c73066b1703e6b1f7c268aeb18",
    "joint-032000": "a8eae3d8b249ee7095ab679a2ea0ba5aeb736c8abcbf075a78640d5e1cd17fe2",
    "joint-036000": "5191c28c6ff1cc31e2fa1fc632ffc949d3b11d2b751c271db20f6abdfdd99bae",
    "joint-040000": "317cdb79a924101bfe0d2d4f4462ca7d3ff24cb1ba3f0a59c3eb932e72c21e89",
    "joint-044000": "345ae638a2564af352a888fb07b8a5f52bb78e711bb36714cecc8562b4f8bfab",
    "joint-048000": "b5e16547ebef7394b529059b376888824eacd1275b53ecef3bdfd4367227b6bc",
}
BASELINE_METRICS_SHA = "4361bdca1a04d4ee955757d8d80fc2598395b69e4295b7d20d3ef484567bc11e"
COLUMNS = ("xyz_mm", "xy_mm", "z_mm", "orientation_deg")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def read_historical(path):
    p.require(p.sha(path) == HISTORICAL_SHA, "Unreviewed historical joint result archive")
    with zipfile.ZipFile(path) as archive:
        for line in archive.read("SHA256SUMS").decode().splitlines():
            checksum, name = line.split("  ", 1)
            p.require(digest(archive.read(name)) == checksum, f"Historical archive member drift: {name}")
        blob = archive.read("evaluation_results.tar.gz")
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as archive:
        manifest = {}
        for line in archive.extractfile("SHA256SUMS").read().decode().splitlines():
            checksum, name = line.split("  ", 1)
            p.require(name not in manifest, "Duplicate archived manifest member")
            manifest[name] = checksum
        files = {}
        for member in archive:
            if member.name not in manifest:
                continue
            raw = archive.extractfile(member).read()
            p.require(digest(raw) == manifest.pop(member.name), f"Historical prediction member drift: {member.name}")
            if member.name.startswith(tuple(f"predictions/{name}/" for name in HISTORICAL_CHECKPOINTS)):
                files[member.name] = raw
    p.require(not manifest, "Missing historical archived prediction members")
    return files


def verify_model(read_bytes, windows, frozen_identity=None, *, decode=True):
    audit_bytes = read_bytes("audit.json")
    audit = json.loads(audit_bytes)
    p.require(read_bytes("audit.json.sha256").decode().split() == [digest(audit_bytes), "audit.json"],
              "Saved audit digest drift")
    p.require(audit["schema"] == "xr1-joint-expanded-val476-result-v2" and audit["stage"] == "val476"
              and audit["representation"] == p.REPRESENTATION and audit["windows"] == len(windows)
              and audit["sealed_test_opened"] is False and audit["historical_token_pixel_parity"] is True,
              "Unqualified saved validation output")
    raw_metrics = read_bytes("metrics.json")
    p.require(digest(raw_metrics) == audit["metrics_sha256"], "Saved metrics hash drift")
    metrics = json.loads(raw_metrics)
    p.require(len(metrics["windows"]) == len(windows), "Saved metrics window count differs")
    identity = [dict(window=row["window"], inputs=row["input_sha256"], noise_sha256=row["noise_sha256"])
                for row in metrics["windows"]]
    p.require([row["window"] for row in identity] == windows and
              (frozen_identity is None or frozen_identity == identity), "Observation, noise or window identities drift")
    p.require(p.digest(identity) == audit["observation_identity"], "Saved observation identity digest differs")
    expected_names = [f"window_{i:03d}.npz" for i in range(1, len(windows)+1)]
    p.require(set(audit["prediction_sha256"]) == set(expected_names), "Saved prediction inventory drift")
    entries = []
    for name, window in zip(expected_names, windows, strict=True):
        raw = read_bytes(name)
        p.require(digest(raw) == audit["prediction_sha256"][name], "Saved window checksum drift")
        if not decode:
            continue
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            p.require(arrays["sample_index"].item() == window["sample_index"] and arrays["seed"].item() == window["seed"],
                      "Saved sample or noise seed differs")
            entries.append({key: arrays[key] for key in ("prediction_absolute_rad_and_gripper",
                            "observation_q_rad", "target_observation_relative_rad_and_gripper",
                            "joint_mask", "common_mask")})
    return entries, identity, metrics["summary"], audit


def actual_val(val, inventory, windows, historical_masks, historical_truth, parent_policy):
    from mibot.utils.joint_expanded_evaluation import common_masks, joint_target

    p.require(val.name == "val" and len(inventory) == 34, "Only the frozen val split may be opened")
    p.verify_files(val, inventory)
    objects = {}
    references = []
    for i, window in enumerate(windows):
        ep, frame = window["episode_relative"], window["frame_index"]
        if ep not in objects:
            obj = p.read(contained(val, ep))
            prop = obj["proprios"]
            q, xyz, angles, grip = (np.asarray(prop[key], dtype=np.float64) for key in
                                    ("joint_pos", "tcp_pos", "tcp_rotvec", "gripper"))
            # The last held TCP immediately before the recorded release is a
            # task-phase reference for descriptive near-hole reporting.
            grip = grip.reshape(-1)
            releases = np.flatnonzero((grip[:-1] == 0) & (grip[1:] == 1))
            release = int(releases[0]) if len(releases) == 1 else None
            objects[ep] = obj, q, xyz, angles, release
        obj, q, xyz, angles, release = objects[ep]
        reference, target, joint_mask, held = joint_target(obj, ep, frame, parent_policy)
        common = common_masks(joint_mask, historical_masks[i], target, historical_truth[i])
        connected = np.logical_and.accumulate(common[:, :6].all(axis=1))
        n = int(connected.sum())
        p.require(frame + n < len(q), "Common prefix extends beyond measured controller rows")
        poses = np.broadcast_to(np.eye(4), (n+1, 4, 4)).copy()
        poses[:, :3, 3] = xyz[frame:frame+n+1]
        poses[:, :3, :3] = rotvec_to_matrix(angles[frame:frame+n+1])
        references.append(dict(q=reference, target=target, mask=joint_mask, common=common, n=n,
                               future_q=q[frame+1:frame+n+1], poses=poses, held=held,
                               near_release_tcp=bool(held and release is not None and frame <= release
                                                     and np.linalg.norm(xyz[frame] - xyz[release]) <= .005)))
    return references


def report_joint(entries, references, chain):
    predictions, poses = [], []
    for row, ref in zip(entries, references, strict=True):
        p.require(np.array_equal(row["observation_q_rad"], ref["q"])
                  and np.array_equal(row["joint_mask"], ref["mask"][:, :7])
                  and np.array_equal(row["common_mask"], ref["common"][:, :7])
                  and np.allclose(row["target_observation_relative_rad_and_gripper"], ref["target"][:, :7],
                                  rtol=0, atol=1e-14), "Joint masks, raw observation or targets drift")
        pred = row["prediction_absolute_rad_and_gripper"]
        p.require(pred.shape == (30, 7) and np.isfinite(pred).all(), "Nonfinite or malformed saved joint prediction")
        predictions.append(pred)
        poses.append(chain(pred[:ref["n"], :6]))
    return np.asarray(predictions), poses


def report_tcp(predictions, masks, references):
    p.require(predictions.shape == (476, 30, 60) and masks.shape == predictions.shape
              and np.isin(masks, (0, 1)).all() and np.isfinite(predictions).all(), "Malformed saved TCP arrays")
    poses, limits = [], []
    for pred, mask, ref in zip(predictions, masks, references, strict=True):
        anchor = ref["poses"][0]
        endpoints, valid = cumulative_tcp_endpoints(anchor[:3, 3], anchor[:3, :3], pred[:, :6], mask[:, :6].astype(bool))
        count = min(int(valid.sum()), ref["n"])
        poses.append(endpoints[:count])
        limits.append(count)
    return poses, np.asarray(limits)


def scopes_for(h, windows, references):
    return ({"all": np.ones(len(windows), dtype=bool),
             "vertical_square_peg": np.array(["/vertical_insertion/square_peg/" in w["episode_relative"] for w in windows]),
             "quiet": np.array([w["selection_category"] == "quiet" for w in windows]),
             "near_hole_release_tcp_proxy": np.array([r["near_release_tcp"] for r in references]),
             "held_prefix": np.array([r["held"] and r["common"][:h, 6].all()
                                      and (r["target"][:h, 6] == 0).all() for r in references])}
            | {suite: np.array([w["suite"] == suite for w in windows]) for suite in sorted({w["suite"] for w in windows})})


def paired(first, second, windows, references):
    episodes = np.array([w["episode_relative"] for w in windows])
    result = {}
    for j, h in enumerate(HORIZONS):
        eligible = np.isfinite(first[:, j, 0]) & np.isfinite(second[:, j, 0])
        result[h] = {}
        for scope, sel in scopes_for(h, windows, references).items():
            mask = eligible & sel
            result[h][scope] = {name: dict(
                first=float(a.mean()) if len(a) else None, second=float(b.mean()) if len(a) else None,
                paired_by_episode=paired_episode_bootstrap(a, b, episodes[mask]))
                for k, name in enumerate(COLUMNS)
                for a, b in [(first[mask, j, k], second[mask, j, k])]}
    return result


def compare(new_results, historical, baseline, val, transfer, output, expanded=None, expanded_sha=None,
            reference_arrays=REFERENCE_ARRAYS):
    manifest = p.read(p.verify_sidecar(transfer / "candidates.json"))
    verified, _ = c.validate_common(transfer / "common.json", manifest["source_sha256"])
    calibration_path = transfer / "calibration.json"
    calibration, chain = verify_calibration(calibration_path, verified["files"]["calibration.json"])
    selection = baseline / "selection476.json"
    p.require(p.sha(selection) == p.SELECTION_SHA and p.sha(reference_arrays) == ARRAYS_SHA,
              "Frozen validation selection or saved Muon48 reference arrays changed")
    selection_json = p.read(selection)
    windows = selection_json["windows"]
    p.require(selection_json["split"] == "val" and len(windows) == 476 and
              sum("/vertical_insertion/square_peg/" in w["episode_relative"] for w in windows) == 42,
              "Wrong frozen validation population")
    p.verify_files(baseline, {"muon48_metrics.json": BASELINE_METRICS_SHA})
    val = val.resolve(strict=True)
    inventory = p.read(p.KIT / "reference/evaluator/local_preflight.json")["validation_json_sha256"]
    policy = p.read(transfer / "qualification.json")["policy"]
    with np.load(reference_arrays, allow_pickle=False) as raw:
        legacy_pred, legacy_masks, legacy_truth = (raw[f"muon48_{field}"] for field in
                                                   ("prediction_physical", "action_mask", "target_physical"))
    refs = actual_val(val, inventory, windows, legacy_masks, legacy_truth, policy)
    p.require([sum(r["n"] >= h for r in refs) for h in HORIZONS] == [476, 476, 476, 451],
              "Contiguous paired validation support drift")
    all_q = np.concatenate([r["future_q"] for r in refs])
    measured = np.concatenate([r["poses"][1:] for r in refs])
    qualified = measured_fk_metrics(chain, all_q, measured, calibration["tolerances"])
    p.require(qualified["passed"], "Measured target endpoints violate fixed-chain consistency")
    archive = read_historical(historical)
    observed, joint_summary, models, grippers, audit_hashes = None, {}, {}, {}, {}
    for name in HISTORICAL_CHECKPOINTS:
        entries, observed, joint_summary[name], audit = verify_model(
            lambda f: archive[f"predictions/{name}/{f}"], windows, observed)
        p.require(audit["new_checkpoint_sha256"] == HISTORICAL_CHECKPOINTS[name]
                  and audit["observation_identity"] == OBSERVATION_SHA, f"Wrong saved historical identity: {name}")
        grippers[name], models[name] = report_joint(entries, refs, chain)
        grippers[name] = grippers[name][..., 6]
        audit_hashes[name] = digest(archive[f"predictions/{name}/audit.json"])
    muon_meta = p.read(baseline / "muon48_metrics.json")
    for row, w, observed_row in zip(muon_meta, windows, observed, strict=True):
        p.require(row["episode"] == w["episode_relative"] and row["frame_index"] == w["frame_index"]
                  and all(row[k] == w[k] for k in ("seed", "sample_index", "repeat", "suite"))
                  and row["input_token_sha256"] == observed_row["inputs"]["token"]
                  and row["input_pixel_sha256"] == observed_row["inputs"]["pixel"], "Muon48 observation identity drift")
    from tools.evaluate_joint_fk import campaign_for, verify_result

    campaign = campaign_for(transfer, manifest, historical, baseline, expanded, expanded_sha,
                            reference_arrays=reference_arrays)
    p.require(p.read(p.verify_sidecar(new_results / "campaign.json")) == campaign, "Paired comparison campaign differs")
    for e in manifest["checkpoints"]:
        root = new_results / "checkpoints" / e["label"]
        entries, _, joint_summary[e["label"]], audit = verify_result(
            root, e, campaign, windows, frozen_identity=observed, decode=True)
        grippers[e["label"]], models[e["label"]] = report_joint(entries, refs, chain)
        grippers[e["label"]] = grippers[e["label"]][..., 6]
        audit_hashes[e["label"]] = p.sha(root / "audit.json")
    models["Muon48"], _ = report_tcp(legacy_pred, legacy_masks, refs)
    grippers["Muon48"] = legacy_pred[..., 6]
    expanded_mask = None
    if expanded is not None:
        p.require(p.sha(expanded) == p.require_sha(expanded_sha), "Expanded TCP saved result checksum drift")
        with np.load(expanded, allow_pickle=False) as raw:
            p.require(raw["observation_identity"].item() == p.digest(observed)
                      and raw["sample_index"].tolist() == [w["sample_index"] for w in windows]
                      and raw["seed"].tolist() == [w["seed"] for w in windows], "Expanded TCP identity drift")
            expanded_pred, expanded_mask = raw["prediction_physical"], raw["action_mask"]
        models["expanded_tcp"], _ = report_tcp(expanded_pred, expanded_mask, refs)
        grippers["expanded_tcp"] = expanded_pred[..., 6]
    truths, held = np.stack([r["target"][:, 6] for r in refs]), np.array([r["held"] for r in refs])
    grip_mask = np.stack([r["common"][:, 6] for r in refs])
    grip_report = {name: gripper_metrics(values, truths,
                                       grip_mask & expanded_mask[..., 6].astype(bool)
                                       if name == "expanded_tcp" else grip_mask, held)
                   for name, values in grippers.items()}
    cartesian = {}
    per_window = []
    conversions = np.array([1000., 1000., 1000., 180 / np.pi])
    for name, poses in models.items():
        errors = np.full((len(windows), len(HORIZONS), 4), np.nan)
        records = []
        for i, (window, ref, predicted) in enumerate(zip(windows, refs, poses, strict=True)):
            endpoints = {}
            for j, h in enumerate(HORIZONS):
                if len(predicted) < h:
                    endpoints[h] = None
                    continue
                actual, estimate = ref["poses"][h], predicted[h-1]
                err = pose_errors(estimate, actual) * conversions
                errors[i, j] = err
                endpoints[h] = dict(predicted_tcp=estimate.tolist(), measured_tcp=actual.tolist(),
                                    errors=dict(zip(COLUMNS, err.tolist(), strict=True)),
                                    stationary_copy_errors=dict(zip(
                                        COLUMNS, (pose_errors(ref["poses"][0], actual)*conversions).tolist(), strict=True)))
            records.append(dict(window=window, endpoints=endpoints, common_valid_rows=ref["n"],
                                near_hole_release_tcp_proxy=ref["near_release_tcp"]))
        cartesian[name] = errors
        per_window.append((name, records))
    comparisons, unavailable = {}, []
    new_by_update = {(e["run_id"], e["step"]): e["label"] for e in manifest["checkpoints"]}
    for (run_id, step), name in new_by_update.items():
        opponents = ["joint-012000", "Muon48"]
        equivalent = f"joint-{c.PARENT_STEP+step:06d}"
        if equivalent in cartesian:
            opponents.append(equivalent)
        else:
            unavailable.append(dict(label=name, baseline=equivalent, reason="equal_exposure_prediction_not_supplied"))
        if "expanded_tcp" in cartesian:
            opponents.append("expanded_tcp")
        if run_id == "joint-fk-001" and ("joint-control-001", step) in new_by_update:
            opponents.append(new_by_update["joint-control-001", step])
        comparisons[name] = {other: paired(cartesian[name], cartesian[other], windows, refs) for other in opponents}

    detail = output.with_name(output.stem + "-windows.jsonl")
    with detail.open("x") as stream:
        for name, rows in per_window:
            for row in rows:
                stream.write(json.dumps(dict(model=name, **row), allow_nan=False, sort_keys=True) + "\n")
    p.write_sidecar(detail)
    p.exclusive_json(output, dict(
        schema="xr1-joint-fk-val476-paired-measured-v1", selection_sha256=p.SELECTION_SHA,
        observation_identity=p.digest(observed), model_prediction_audits=audit_hashes,
        calibration_sha256=verified["files"]["calibration.json"],
        qualification_sha256=verified["files"]["measured_fk_qualification.json"],
        historical_joint_archive_sha256=HISTORICAL_SHA, muon48_reference_sha256=ARRAYS_SHA,
        expanded_tcp_sha256=expanded_sha, expanded_tcp_available=expanded is not None,
        measured_q_to_tcp=qualified, joint_and_stationary_copy=joint_summary, gripper=grip_report,
        comparisons=comparisons, unavailable_equal_exposure=unavailable, per_window_sha256=p.sha(detail),
        near_hole_scope="held anchor within 5 mm of the unique pre-release measured TCP in that episode",
        checkpoint_selection_scope="VAL476 validation-based selection", sealed_test_opened=False))
    p.write_sidecar(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("new-results", "historical-joint-results", "baseline", "val", "transfer", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--expanded-tcp-windows", type=Path)
    parser.add_argument("--expanded-tcp-sha256")
    parser.add_argument("--muon48-reference", type=Path, default=REFERENCE_ARRAYS)
    args = parser.parse_args()
    compare(args.new_results, args.historical_joint_results, args.baseline, args.val, args.transfer, args.output,
            args.expanded_tcp_windows, args.expanded_tcp_sha256, args.muon48_reference)


if __name__ == "__main__":
    main()
