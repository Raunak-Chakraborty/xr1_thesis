"""CPU-only bounded readout for a reviewed, keyed feature export."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from artifacts import contained, read, require, verify
from corpus import episodes, index
from scoring import direction, features, paired, ridge_fit, ridge_predict


def readout(receipt, splits):
    meta = read(receipt)
    require(meta["schema"] == "xr1-feature-export-v1" and meta["test_opened"] is False
            and set(meta["splits"]) == {"train", "val"} and len(meta["features"]) > 0,
            "Unsupported or unqualified feature receipt")
    groups, rows = {}, {}
    archive = contained(receipt.parent, meta["npz"])
    verify(archive, meta["sha256"])
    require(archive.stat().st_size <= 256 * 1024**2, "Feature export is too large")
    for split in ("train", "val"):
        corpus = splits / split
        hashes = index(corpus)
        require(meta["splits"][split] == hashes, f"Feature {split} corpus mismatch")
        windows = meta["windows"][split]
        wanted = defaultdict(list)
        for row, w in enumerate(windows):
            wanted[w["episode"]].append((row, w["frame"]))
        require(set(wanted) <= set(hashes) and len({(w["episode"], w["frame"]) for w in windows}) == len(windows)
                and 0 < len(windows) <= 8192, "Feature row count or identity mismatch")
        groups[split] = set(wanted)
        labels, joints, tasks, phases = {}, {}, {}, {}
        for ep in episodes(corpus, {name: hashes[name] for name in sorted(wanted)}):
            for row, frame in wanted[ep.name]:
                g = ep.goal(frame)
                require(g is not None, "Feature row lacks contiguous held goal proxy")
                labels[row] = g[:2] * 1000
                joints[row] = features(ep, frame)
                tasks[row] = ep.task
                phases[row] = ep.phase(frame)
        rows[split] = (windows, np.stack([labels[i] for i in range(len(windows))]),
                       np.stack([joints[i] for i in range(len(windows))]), tasks, phases)
    require(not groups["train"] & groups["val"], "Feature train/validation episode leakage")
    tw, y_train, j_train, t_train, _ = rows["train"]
    vw, y_val, j_val, t_val, p_val = rows["val"]
    task_means = {task: y_train[[i for i in range(len(tw)) if t_train[i] == task]].mean(axis=0)
                  for task in set(t_train.values())}
    result = {}
    with np.load(archive, allow_pickle=False) as data:
        for name in ("joints_only", "shuffled_train_labels", *meta["features"]):
            if name in {"joints_only", "shuffled_train_labels"}:
                x, v = j_train, j_val
            else:
                x, v = data["train_" + name], data["val_" + name]
            require(x.ndim == v.ndim == 2 and x.shape == (len(tw), v.shape[1])
                    and v.shape[0] == len(vw) and 0 < v.shape[1] <= 1024
                    and np.isfinite(x).all() and np.isfinite(v).all(), f"Malformed bounded feature: {name}")
            labels = y_train
            if name == "shuffled_train_labels":
                labels = y_train[np.random.default_rng(20261226).permutation(len(y_train))]
            predicted = ridge_predict(ridge_fit(x.astype(float), labels), v.astype(float))
            values = []
            for i, w in enumerate(vw):
                mean = task_means.get(t_val[i])
                values.append(w | dict(seed=0, phase=p_val[i], xy_mm=float(np.linalg.norm(predicted[i] - y_val[i])),
                                       direction=None if mean is None else direction(
                                           predicted[i] - mean, y_val[i] - mean)["same_direction"]))
            result[name] = {phase: {metric: paired([row for row in values if phase == "all" or row["phase"] == phase],
                                                   lambda r: r[metric])
                                    for metric in ("xy_mm", "direction")}
                            for phase in ["all", *sorted(set(p_val.values()))]}
    return dict(receipt=str(receipt), features=result, train_episodes=len(groups["train"]),
                val_episodes=len(groups["val"]), artifact_sha256=meta["sha256"], test_opened=False)
