"""VAL476 physical TCP metrics, paired by episode against saved Muon48 output."""
from collections import defaultdict

import numpy as np

from mibot.utils import tcp_continuation_contract as c
from mibot.utils.tcp_continuation_replay import so3_numpy, task


def paths(pred, truth):
    translation = pred[:, :3].cumsum(0) * 1000
    target = truth[:, :3].cumsum(0) * 1000
    rotation, true_rotation = so3_numpy(pred[:, 3:6]), so3_numpy(truth[:, 3:6])
    a = b = np.eye(3)
    angle = []
    for rp, rt in zip(rotation, true_rotation, strict=True):
        a, b = rp @ a, rt @ b
        chord = np.linalg.norm(a - b) / np.sqrt(2)
        angle.append(float(np.degrees(2 * np.arcsin(np.clip(chord / 2, 0, 1)))))
    return translation, target, np.asarray(angle)


def window_metrics(pred, truth, mask, normalized_error, prefix, release):
    c.parent.require(pred.shape == truth.shape == mask.shape == (30, 60), "Invalid VAL476 action array")
    c.parent.require(np.isfinite(pred[mask]).all() and np.isfinite(truth[mask]).all(), "Nonfinite supervised evaluation")
    prefix = min(prefix, int(np.logical_and.accumulate(mask[:, :6].all(1)).sum()))
    result = {}
    if prefix:
        p, t, angle = paths(pred[:prefix], truth[:prefix])
        err = p - t
        for h in c.HORIZONS:
            if h > prefix:
                continue
            j = h - 1
            pm, tm = float(np.linalg.norm(p[j])), float(np.linalg.norm(t[j]))
            # Axial/lateral values are signed base coordinates. For angled tasks
            # the signed along-motion value uses the demonstrated endpoint direction.
            result.update({
                f"h{h}_xyz_mm": float(np.linalg.norm(err[j])),
                f"h{h}_xy_mm": float(np.linalg.norm(err[j, :2])),
                f"h{h}_rotation_deg": float(angle[j]),
                f"h{h}_waypoint_mm": float(np.linalg.norm(err[:h], axis=1).mean()),
                f"h{h}_waypoint_rotation_deg": float(angle[:h].mean()),
                f"h{h}_lateral_x_mm": float(err[j, 0]), f"h{h}_lateral_y_mm": float(err[j, 1]),
                f"h{h}_base_z_mm": float(err[j, 2]),
                f"h{h}_waypoint_lateral_x_mm": float(err[:h, 0].mean()),
                f"h{h}_waypoint_lateral_y_mm": float(err[:h, 1].mean()),
                f"h{h}_waypoint_base_z_mm": float(err[:h, 2].mean()),
                f"h{h}_movement_over_mm": max(0., pm - tm), f"h{h}_movement_under_mm": max(0., tm - pm),
            })
            if tm > 1e-9:
                result[f"h{h}_along_target_mm"] = float(err[j] @ t[j] / tm)
                result[f"h{h}_waypoint_along_target_mm"] = float((err[:h] @ t[j]).mean() / tm)
    if mask[:5, :6].any():
        result["first5_normalized_motion_mae"] = float(np.abs(normalized_error[:5, :6][mask[:5, :6]]).mean())
    held = mask[:, 6] & (truth[:, 6] < .5)
    opened = pred[:, 6] >= .5
    known_release = release is not None and mask[release, 6] and truth[release, 6] >= .5
    result.update(false_open_rows=int((held & opened).sum()), held_rows=int(held.sum()),
                  first_release_rows=int(known_release),
                  first_release_recalled=int(known_release and opened[release]))
    return result


def group_names(window, near):
    episode = window["episode_relative"]
    names = ["all", "suite/" + window["suite"], "task/" + task(episode)]
    if near:
        names.append("near_release_5mm")
    if window["selection_category"] == "quiet":
        names.append("quiet")
    if "/vertical_insertion/square_peg/" in episode:
        names.append("vertical_square_peg")
    return names


def paired_by_episode(candidate, baseline, episodes, seed=20261214, draws=4000):
    c.parent.require(len(candidate) == len(baseline) == len(episodes) and len(episodes) > 0, "Unpaired metrics")
    groups = defaultdict(list)
    for value, reference, episode in zip(candidate, baseline, episodes, strict=True):
        groups[episode].append(value - reference)
    per = {episode: dict(mean=float(np.mean(values)), count=len(values))
           for episode, values in sorted(groups.items())}
    sums = np.array([sum(values) for _, values in sorted(groups.items())])
    counts = np.array([row["count"] for row in per.values()])
    sampled = np.random.default_rng(seed).integers(len(per), size=(draws, len(per)))
    means = sums[sampled].sum(1) / counts[sampled].sum(1)
    return dict(candidate=float(np.mean(candidate)), baseline=float(np.mean(baseline)),
                difference=float(sums.sum() / counts.sum()), episodes=len(per), windows=len(episodes),
                ci95=np.quantile(means, [.025, .975]).tolist(), per_episode=per)


def summarize(rows, baseline, windows, index):
    grouped = defaultdict(list)
    for i, (window, meta) in enumerate(zip(windows, index, strict=True)):
        for name in group_names(window, meta["near"]):
            grouped[name].append(i)
    output = {}
    for group, slots in sorted(grouped.items()):
        reports = {}
        # Paired all/special groups; task rows also retain each represented episode.
        for key in sorted({key for i in slots for key in rows[i]}):
            valid = [i for i in slots if key in rows[i] and key in baseline[i]]
            if valid:
                reports[key] = paired_by_episode([rows[i][key] for i in valid], [baseline[i][key] for i in valid],
                                                  [windows[i]["episode_relative"] for i in valid])
        for model, records in (("candidate", rows), ("baseline", baseline)):
            def rate(numerator, denominator):
                values = [records[i] for i in slots]
                count = sum(row[denominator] for row in values)
                matched = sum(row[numerator] for row in values)
                return dict(rows=count, matches=matched, rate=matched / count if count else None)

            reports[model + "_gripper"] = dict(false_open=rate("false_open_rows", "held_rows"),
                                               exact_release_recall=rate("first_release_recalled", "first_release_rows"))
        output[group] = reports
    return output


GATES = {
    ("vertical_square_peg", "h8_xy_mm"): .90,
    ("near_release_5mm", "h8_xyz_mm"): .90,
    ("all", "h3_xyz_mm"): 1.05,
    ("all", "h8_xyz_mm"): 1.05,
    ("all", "h8_rotation_deg"): 1.05,
    ("quiet", "h8_xyz_mm"): 1.05,
    ("quiet", "h8_rotation_deg"): 1.05,
    ("all", "h30_xyz_mm"): 1.05,
    ("all", "h30_rotation_deg"): 1.05,
}


def select(reports):
    audit, passing = {}, {}
    for label, grouped in reports.items():
        ratios = {}
        for (group, metric), cutoff in GATES.items():
            row = grouped[group][metric]
            ratios[f"{group}/{metric}"] = row["candidate"] / row["baseline"]
        pass_gate = all(value <= cutoff for value, cutoff in zip(ratios.values(), GATES.values(), strict=True))
        audit[label] = dict(passes=pass_gate, ratios=ratios)
        if pass_gate:
            passing[label] = list(ratios.values())
    front = [label for label, values in passing.items()
             if not any(all(a <= b for a, b in zip(other, values, strict=True))
                        and any(a < b for a, b in zip(other, values, strict=True)) for other in passing.values())]
    winner = min(front, key=lambda label: (float(np.mean(passing[label][:2])), label)) if front else "Muon48"
    return dict(selected=winner, pareto=sorted(front), candidates=audit, square_peg_episodes=3,
                rule="all gates, then nondominated, then mean of the two priority ratios and lexical tie break")
