"""Imports for the pinned VAL476 archives. This module has no Torch dependency."""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

from artifacts import HERE, contained, digest, read, require, sha, verify, checked_receipt, HEX
from geometry import historical, prefix, target_check
from scoring import paired, summarize, window_scores


ARRAY_SHA = "7b91ae673eeae041069a30086c02e18642c60715b0ea2764e93d12639cdc1381"
NORMS = {
    "mean": "45a9eca22f1aad531bf819d1a92b5b0f8e516ab40bb78730e78b59728bbd0485",
    "std": "db6bd8b7dff12de91ccbed93758127d83c1915b9243456461b1d0fcf2cc19aff",
    "q01": "bc6f2f66ffd59c0fc51a964fc1143f7eadad4e7944c9bda90000915a42fd1b9f",
    "q99": "df1cbd7bf0ce45254fc93f21976a80d6cc6e1013c0c7c59365155c65bcb298b8",
}
EXPECTED = dict(h3_xyz_mm=.10932197612763965, h8_xyz_mm=.32474597734308613,
                square_h8_base_xy_mm=.2112091029678518, near_release_h8_xyz_mm=.20984623776697117)


def legacy_config(path):
    verify(path, read(HERE / "reference/legacy_identity.json")["legacy_config_sha256"])
    config = read(path)
    data = config["data"]["params"]["train_datasets"]
    require(data["action_length"] == 30 and data["use_wrench"] is False
            and data["semantic_action_key"] == "actions.semantic", "Historical action contract changed")
    for key, checksum in NORMS.items():
        a = np.ascontiguousarray(data[key], dtype="<f4")
        shape = (30, 60) if key in ("mean", "std") else (1, 60)
        require(a.shape == shape and hashlib.sha256(a.tobytes()).hexdigest() == checksum,
                f"Historical {key} differs")
    return config


def physical(norm, data):
    return norm.astype(np.float32) * (np.asarray(data["std"], np.float32) + np.float32(1e-6)) + np.asarray(
        data["mean"], np.float32)


@dataclass
class Archive:
    label: str
    norm: np.ndarray
    pred: np.ndarray
    truth: np.ndarray
    mask: np.ndarray
    provenance: dict

    def checked(self, data, n=476):
        require(all(a.shape == (n, 30, 60) for a in (self.norm, self.pred, self.truth, self.mask))
                and all(np.isfinite(a).all() for a in (self.norm, self.pred, self.truth))
                and np.isin(self.mask, [0, 1]).all(), f"Invalid saved prediction shape/value: {self.label}")
        np.testing.assert_allclose(physical(self.norm, data), self.pred, atol=1e-8, rtol=0)
        self.mask = self.mask.astype(bool)
        return self


def reference(path, data):
    verify(path, ARRAY_SHA)
    with np.load(path, allow_pickle=False) as archive:
        for label in ("muon48", "adamw36"):
            keys = [f"{label}_{key}" for key in ("prediction_physical", "target_physical", "action_mask")]
            # The pinned physical keys are used in legacy finalizers. Accept only the two
            # explicit normalized spellings, and check agreement if both are present.
            norm_keys = [f"{label}_{key}" for key in ("prediction_normalized", "prediction_norm")
                         if f"{label}_{key}" in archive]
            if norm_keys:
                normal = archive[norm_keys[0]]
                for key in norm_keys[1:]:
                    require(np.array_equal(archive[key], normal), "Conflicting reference normalized arrays")
            else:
                normal = ((archive[keys[0]] - np.asarray(data["mean"], np.float32))
                          / (np.asarray(data["std"], np.float32) + np.float32(1e-6)))
            pred, truth, mask = [archive[k] for k in keys]
            yield Archive(label, normal, pred, truth, mask,
                          dict(path=str(path), sha256=ARRAY_SHA, keys=keys + norm_keys,
                               normalized_source=norm_keys or "recovered_from_physical")).checked(data)


def legacy_regression(archive, windows, episodes):
    old_rows = read(HERE / "reference/val476_common_prefix.json")["windows"]
    values = {k: [] for k in EXPECTED}
    for i, (w, old) in enumerate(zip(windows, old_rows, strict=True)):
        ep = episodes[w["episode_relative"]]
        f = w["frame_index"]
        require((w["episode_relative"], f, w["seed"]) == (old["episode"], old["frame"], old["seed"]),
                "Legacy support schedule mismatch")
        gr = ep.grip
        changes = np.flatnonzero((gr[:-1] == 0) & (gr[1:] == 1))
        release = int(changes[0]) if len(changes) == 1 else None
        near = bool(gr[f] == 0 and release is not None and f <= release
                    and np.linalg.norm(ep.position[f] - ep.position[release]) <= .005)
        require(old["near"] == near and f + old["valid"] < len(gr), "Old release/support binding drift")
        valid = min(old["valid"], prefix(archive.mask[i, :, :6].all(axis=1)))
        p = archive.pred[i, :valid, :3].cumsum(axis=0) * 1000
        t = archive.truth[i, :valid, :3].cumsum(axis=0) * 1000
        for h in (3, 8):
            if valid >= h:
                err = p[h - 1] - t[h - 1]
                values[f"h{h}_xyz_mm"].append(np.linalg.norm(err))
                if h == 8 and "/vertical_insertion/square_peg/" in ep.name:
                    values["square_h8_base_xy_mm"].append(np.linalg.norm(err[:2]))
                if h == 8 and near:
                    values["near_release_h8_xyz_mm"].append(np.linalg.norm(err))
    result = {}
    for key, expected in EXPECTED.items():
        require(len(values[key]) > 0, f"No support for legacy regression: {key}")
        actual = float(np.mean(values[key]))
        require(abs(actual - expected) < 2e-6, f"Muon48 legacy metric regression {key}: {actual} vs {expected}")
        result[key] = dict(actual=actual, expected=expected, rows=len(values[key]))
    return result


def import_saved(root, family, windows, base, data):
    """Yield declared audited candidates. Historical joint-action archives are excluded upstream."""
    refs = read(HERE / "reference/val476_inputs.json")
    candidates = {}
    pattern = "gpu-*/attempt-*/*/audit.json" if family == "gen_align_results" else "**/audit.json"
    audits = list(root.glob(pattern))
    if family != "gen_align_results":
        audits.extend(root.glob("**/*_audit.json"))
    audited_parents = set()
    for source in sorted(set(audits)):
        source = contained(root, source.relative_to(root))
        audit = (checked_receipt(source) if family == "gen_align_results"
                 or source.with_suffix(".json.sha256").exists() else read(source))
        parent = source.parent
        label = audit.get("entry", {}).get("label", parent.name)
        if source.name.endswith("_audit.json"):
            label = source.name.removesuffix("_audit.json")
            parent = root / source.parent.relative_to(root) / label
        audited_parents.add(parent.resolve())
        if audit.get("windows") != len(windows):
            continue
        checksum = (audit.get("entry", {}).get("sha256") if family in {"gen_align_results", "last2_results"} else
                    audit.get("checkpoint_sha256", audit.get("new_checkpoint_sha256")))
        require(isinstance(checksum, str) and HEX.fullmatch(checksum), f"Missing checkpoint binding: {source}")
        if family in {"gen_align_results", "last2_results"}:
            if family == "gen_align_results":
                require(read(contained(parent.parent, "parity.json")) == audit["parity"] | {
                    "exact": True, "windows": np.linspace(0, 475, 6, dtype=int).tolist()},
                    f"Missing exact historical parity: {source}")
                array_path = contained(parent, "predictions.npz")
                verify(array_path, audit["predictions_sha256"])
                norm_key = "predictions"
            else:
                require(audit["parity"]["exact"] is True
                        and audit["parity"]["selection"] == read(HERE / "reference/legacy_identity.json")["selection_sha256"],
                        f"Last2 archive lacks exact frozen parity: {source}")
                for name, value in audit["artifacts"].items():
                    verify(contained(parent, name), value)
                array_path = contained(parent, "predictions.npz")
                norm_key = "prediction_normalized"
            with np.load(array_path, allow_pickle=False) as z:
                for key, expected in (
                    ("samples", [w["sample_index"] for w in windows]), ("seeds", [w["seed"] for w in windows]),
                    ("tokens", [r["input_token_sha256"] for r in refs]),
                    ("pixels", [r["input_pixel_sha256"] for r in refs]),
                ):
                    require(z[key].tolist() == expected, f"Archived {key} pairing differs: {source}")
                norm = z[norm_key]
                if family == "last2_results":
                    require(np.array_equal(z["action_mask"].astype(bool), base.mask), "Last2 mask changed")
                    np.testing.assert_allclose(z["target_physical"], base.truth, atol=1e-8, rtol=0)
                    np.testing.assert_allclose(z["prediction_physical"], physical(norm, data), atol=1e-8, rtol=0)
            pred, truth, mask = physical(norm, data), base.truth, base.mask
        else:
            require(audit.get("test_used", audit.get("sealed_test_opened")) is False,
                    f"Unverified split in historical receipt: {source}")
            if family == "expanded_results":
                require(audit.get("stage") == "val476" and audit.get("historical_input_parity") is True,
                        f"Expanded archive lacks frozen parity: {source}")
                workers = [parent.parent, *sorted((parent.parent / "history").glob("attempt-*"))]
                qualified = False
                for worker in workers:
                    if not (worker / "plan.json.sha256").is_file() or not (worker / "parity.json").is_file():
                        continue
                    plan = checked_receipt(worker / "plan.json")
                    proof = read(contained(worker, "parity.json"))
                    if (proof.get("exact") is True and proof.get("stage") == "val476"
                            and proof.get("gpu") == plan["gpu"] and len(plan["parity"]) == 2
                            and proof.get("checkpoint_a") == plan["parity"][0]["sha256"]
                            and proof.get("checkpoint_b") == plan["parity"][1]["sha256"]
                            and any(e["label"] == label and e["sha256"] == checksum for e in plan["entries"])):
                        qualified = True
                        break
                require(qualified, f"No expanded worker plan and exact parity proof: {source}")
            metrics = contained(parent, "metrics.json")
            verify(metrics, audit["metrics_sha256"])
            rows = read(metrics)["windows"]
            hashes = audit["prediction_sha256"]
            names = [f"window_{i:02d}.npz" for i in range(1, len(windows) + 1)]
            require(set(hashes) == set(names) and len(rows) == len(windows), f"Incomplete archive: {source}")
            arrays = []
            for name, row, ref in zip(names, rows, refs, strict=True):
                require(all(row.get(k if k != "episode" or family != "expanded_results" else "episode_relative") == v
                            for k, v in ref.items()), f"Historical row pairing differs: {source} {name}")
                path = contained(parent, name)
                verify(path, hashes[name])
                with np.load(path, allow_pickle=False) as z:
                    require(z["sample_index"].item() == ref["sample_index"] and z["seed"].item() == ref["seed"],
                            f"Historical NPZ pairing differs: {path}")
                    arrays.append([z[k] for k in ("prediction_normalized", "prediction_physical",
                                                   "target_physical", "action_mask")])
            norm, pred, truth, mask = map(np.stack, zip(*arrays, strict=True))
            require(np.array_equal(mask.astype(bool), base.mask), f"Historical archive masks drifted: {source}")
            np.testing.assert_allclose(truth, base.truth, atol=1e-8, rtol=0)
        prior = candidates.get(label)
        if prior is not None:
            require(prior[0] == checksum and np.array_equal(prior[1], norm), f"Conflicting archived retries: {label}")
            continue
        candidates[label] = checksum, norm
        yield Archive(f"{family}/{label}", norm, pred, truth, mask,
                      dict(audit=str(source), audit_sha256=sha(source), checkpoint_sha256=checksum,
                           archive_format=family if family in {"gen_align_results", "last2_results"} else "per-window NPZ")
                      ).checked(data)


    # infer_one_muon and evaluate_one write per-window files with a metrics.json index
    # before any campaign receipt exists. Bind the actual bytes and validate all rows
    # against the fixed immutable archive, and expose that there is no checkpoint digest.
    if family in {"muon_results", "natural_results", "adamw_results"}:
        for metrics in sorted(root.glob("**/metrics.json")):
            metrics = contained(root, metrics.relative_to(root))
            if metrics.parent.resolve() in audited_parents:
                continue
            report = read(metrics)
            rows = report.get("windows", [])
            if len(rows) != len(windows):
                continue
            label, step = report.get("model"), report.get("checkpoint_step")
            require(isinstance(label, str) and label == metrics.parent.name and type(step) is int,
                    f"Missing legacy candidate identity: {metrics}")
            arrays, hashes = [], {}
            for i, (row, ref) in enumerate(zip(rows, refs, strict=True), 1):
                require(all(row.get(k) == v for k, v in ref.items()), f"Legacy row pairing differs: {metrics} row {i}")
                file = contained(metrics.parent, f"window_{i:02d}.npz")
                hashes[file.name] = sha(file)
                with np.load(file, allow_pickle=False) as z:
                    require(z["sample_index"].item() == ref["sample_index"] and z["seed"].item() == ref["seed"],
                            f"Unbound legacy NPZ row: {file}")
                    arrays.append([z[k] for k in ("prediction_normalized", "prediction_physical",
                                                   "target_physical", "action_mask")])
            norm, pred, truth, mask = map(np.stack, zip(*arrays, strict=True))
            require(np.array_equal(mask.astype(bool), base.mask), f"Legacy mask drift: {metrics}")
            np.testing.assert_allclose(truth, base.truth, atol=1e-8, rtol=0)
            require(label not in candidates, f"Duplicate legacy label: {label}")
            candidates[label] = None, norm
            yield Archive(f"{family}/{label}", norm, pred, truth, mask, dict(
                metrics=str(metrics), metrics_sha256=sha(metrics), predictions_manifest_sha256=digest(hashes),
                prediction_sha256=hashes, step=step, checkpoint_sha256=None,
                binding="frozen tokens/pixels, seeds, targets and masks; no upstream checkpoint receipt")
                         ).checked(data)


def score_archive(archive, windows, episodes, baselines, *, native=False, common_mask=None):
    rows = []
    for i, w in enumerate(windows):
        ep = episodes[w["episode_relative"]]
        f = w["frame_index"]
        mask = archive.mask[i] if common_mask is None else archive.mask[i] & common_mask[i]
        support = ep.support(f, mask)
        n = support["common"]
        if n and not native:
            target_check(historical(archive.truth[i, :n], ep.orientation[f]), ep.truth(f, n),
                         translation_atol=1e-8, rotation_atol=1e-7)
        path = historical(archive.pred[i, :n], ep.orientation[f])
        scores, timing = window_scores(path, ep, f, support, baselines)
        goal = ep.goal(f)
        rows.append(dict(row=i, episode=ep.name, frame=f, seed=w["seed"], prompt_seed=w["prompt_seed"],
                         suite=w["suite"], repeat=w["repeat"], category=w["selection_category"], task=ep.task,
                         phase=ep.phase(f), held=bool(ep.grip[f] == 0),
                         goal_axial_mm=float(goal[2] * 1000) if goal is not None else None,
                         support=support, horizons=scores, events=timing))
    return rows, summarize(rows, baselines_tasks(episodes, baselines))


def baselines_tasks(episodes, baselines):
    return {ep.task for ep in episodes.values()} | {task for task, _ in baselines.fits}


def compare(rows, reference_rows):
    results = {}
    for horizon in ("3", "5", "8", "15", "30"):
        for field in ("tool_xy_mm", "base_xy_mm", "xyz_mm", "orientation_deg"):
            differences = []
            for a, b in zip(rows, reference_rows, strict=True):
                require(all(a[k] == b[k] for k in ("row", "episode", "frame", "seed", "prompt_seed")),
                        "Paired result coordinates differ")
                if horizon in a["horizons"] and horizon in b["horizons"]:
                    differences.append(a | {"delta": a["horizons"][horizon][field] - b["horizons"][horizon][field]})
            results[f"H{horizon}/{field}"] = paired(differences, lambda r: r["delta"])
    return results
