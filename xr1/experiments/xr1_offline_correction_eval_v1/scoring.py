"""Frame-aligned physical metrics, train-only baselines, and paired aggregation."""
from collections import defaultdict

import numpy as np

from geometry import HORIZONS, angle, increments, inverse, rotate, rotvec


DEADBAND_MM = .05
GOAL_MIN_MM = .5
PRIMARY = "paired_skill_vs_state_velocity"
EVENT_THRESHOLDS = ((.025, .125), (.05, .25), (.1, .5))


def direction(pred, truth, deadband=DEADBAND_MM):
    nt, npred = np.linalg.norm(truth), np.linalg.norm(pred)
    if nt <= deadband:
        return dict(projection=None, cosine=None, gain=None, same_direction=None)
    projection = float(pred @ truth / nt)
    return dict(projection=projection,
                cosine=float(np.clip(projection / npred, -1, 1)) if npred > deadband else None,
                gain=float(projection / nt), same_direction=float(projection > deadband))


def endpoint(path, target, horizon, task_mean=None):
    pred, truth = path.tool[:horizon] * 1000, target.tool[:horizon] * 1000
    err = path.base[:horizon] * 1000 - target.base[:horizon] * 1000
    local = pred[-1] - truth[-1]
    a, b = path.orientation[:horizon], target.orientation[:horizon]
    deg = np.degrees(angle(a, b))
    pred_delta, pred_rot = increments(type(path)(path.base[:horizon], a, path.anchor))
    true_delta, true_rot = increments(type(target)(target.base[:horizon], b, target.anchor))
    scores = dict(xyz_mm=float(np.linalg.norm(err[-1])), base_xy_mm=float(np.linalg.norm(err[-1, :2])),
                  tool_xy_mm=float(np.linalg.norm(local[:2])), tool_axial_mm=float(local[2]),
                  tool_x_mm=float(local[0]), tool_y_mm=float(local[1]),
                  orientation_deg=float(deg[-1]), waypoint_xyz_mm=float(np.linalg.norm(err, axis=1).mean()),
                  waypoint_orientation_deg=float(deg.mean()),
                  step_xyz_mm=float(np.linalg.norm(pred_delta - true_delta, axis=1).mean() * 1000),
                  step_orientation_deg=float(np.degrees(angle(pred_rot, true_rot)).mean()),
                  pred_xy_mm=float(np.linalg.norm(pred[-1, :2])),
                  target_xy_mm=float(np.linalg.norm(truth[-1, :2])))
    if horizon == 8:
        scores["quiet_drift_xy_mm"] = scores["pred_xy_mm"] if scores["target_xy_mm"] < .05 else None
    for axis, key in enumerate(("x", "y")):
        scores[f"{key}_sign"] = (float(np.sign(pred[-1, axis]) == np.sign(truth[-1, axis])
                                       and abs(pred[-1, axis]) > DEADBAND_MM)
                                  if abs(truth[-1, axis]) > DEADBAND_MM else None)
    for name, result in (
        ("lateral", direction(pred[-1, :2], truth[-1, :2])),
        ("rotation", direction(np.degrees(rotvec(relative(path.anchor, a[-1]))),
                               np.degrees(rotvec(relative(target.anchor, b[-1]))), .05)),
    ):
        scores.update({f"{name}_{key}": val for key, val in result.items()})
    if task_mean is not None:
        scores.update({f"mean_removed_{k}": v for k, v in
                       direction(pred[-1, :2] - task_mean[:2], truth[-1, :2] - task_mean[:2]).items()})
    return scores


def relative(anchor, orientation):
    from geometry import mul
    return mul(inverse(anchor), orientation)


def events(path, target, steps):
    """Lag-8 motion. Three low/high confirmations for onset, two signed for reversal."""
    if steps < 8:
        return {}
    pred = np.vstack((np.zeros((1, 2)), path.tool[:steps, :2])) * 1000
    truth = np.vstack((np.zeros((1, 2)), target.tool[:steps, :2])) * 1000
    pred, truth = pred[8:] - pred[:-8], truth[8:] - truth[:-8]
    results = {}
    for quiet, moving in EVENT_THRESHOLDS:
        def classify(values):
            norm = np.linalg.norm(values, axis=1)
            return norm < quiet, norm > moving

        def starts(quiet_flags, moving_flags):
            result = []
            for i in range(3, len(quiet_flags) - 2):
                if moving_flags[i - 1] or not moving_flags[i:i+3].all():
                    continue
                for end in range(i, max(2, i - 6), -1):
                    if quiet_flags[end-3:end].all():
                        result.append(i)
                        break
                    if moving_flags[end - 1]:
                        break
            return result

        q, m = classify(truth)
        pq, pm = classify(pred)
        observed, predicted = starts(q, m), starts(pq, pm)
        delays = [min(predicted, key=lambda p: abs(p - i)) - i for i in observed if predicted]
        matched = sum(any(abs(p - i) <= 3 for p in predicted) for i in observed)
        reversals = []
        for axis in (0, 1):
            t, p = truth[:, axis], pred[:, axis]
            for after in range(2, len(t) - 1):
                sign = np.sign(t[after])
                if abs(t[after - 1]) > moving and np.sign(t[after - 1]) == sign:
                    continue
                if not (abs(t[after:after+2]) > moving).all() or np.sign(t[after + 1]) != sign:
                    continue
                for before in range(after, max(1, after - 6), -1):
                    indices = [before - 2, before - 1, after, after + 1]
                    if (abs(t[before-2:before]) > moving).all() and (np.sign(t[before-2:before]) == -sign).all():
                        reversals.append(bool((abs(p[indices]) > moving).all()
                                              and np.array_equal(np.sign(t[indices]), np.sign(p[indices]))))
                        break
                    if abs(t[before - 1]) > moving and before < after:
                        break
        results[f"{quiet:g}/{moving:g}"] = dict(quiet_windows=int(q.sum()), moving_windows=int(m.sum()),
            quiet_pred_drift_mm=float(np.linalg.norm(pred[q], axis=1).mean()) if q.any() else None,
            onset=len(observed), onset_matches=matched, onset_false_positives=sum(
                not any(abs(p - i) <= 3 for i in observed) for p in predicted),
            onset_nearest_delay_steps=delays, reversals=len(reversals), reversal_matches=sum(reversals))
    return results


def features(episode, frame):
    return np.r_[episode.joints[frame], episode.grip[frame]]


def state_features(episode, frame):
    """Past motion in the tool frame. Muon48 receives it as joint velocity, so it must not count as skill.

    Joints are left out on purpose: their ridge extrapolates to new plate poses and can lose to no motion.
    """
    return episode.tool_velocity(frame) * 1000


def ridge_fit(x, y, penalty=10.):
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-8)
    z = (x - center) / scale
    y_mean = y.mean(axis=0)
    coef = np.linalg.solve(z.T @ z + penalty * np.eye(z.shape[1]), z.T @ (y - y_mean))
    return center, scale, y_mean, coef


def ridge_predict(fit, x):
    center, scale, mean, coef = fit
    return mean + (x - center) / scale @ coef


class Baselines:
    """Fixed stride-5 training starts. All fits stratified by exact task and horizon."""

    def __init__(self, train_episodes, val_names, *, val_sources=()):
        groups = defaultdict(list)
        self.episodes = set()
        source_episodes = set(val_sources)
        for ep in train_episodes:
            if ep.name in val_names or ep.name in self.episodes or ep.source_episode in source_episodes:
                raise RuntimeError(f"Episode leakage: {ep.name}")
            self.episodes.add(ep.name)
            source_episodes.add(ep.source_episode)
            for frame in range(0, len(ep.grip), 5):
                n = ep.held_length[frame]
                if n < HORIZONS[0]:
                    continue
                q = ep.orientation[frame]
                x = features(ep, frame)
                state = state_features(ep, frame)
                goal = ep.goal(frame)
                available = [h for h in HORIZONS if h <= n]
                offsets = rotate(inverse(q), ep.position[frame + np.asarray(available)] - ep.position[frame]) * 1000
                for h, y in zip(available, offsets, strict=True):
                    groups[ep.task, h].append((ep.name, x, y, goal, ep.position[frame], q, state))
        self.fits = {}
        for key, records in groups.items():
            episode, x, y, goal, position, orientation, state = zip(*records)
            x, y = np.asarray(x), np.asarray(y)
            valid = np.array([g is not None for g in goal])
            oracle = (ridge_fit(np.column_stack((x[valid], np.asarray([g for g in goal if g is not None]) * 1000)),
                                y[valid]) if valid.any() else None)
            self.fits[key] = (x, y, ridge_fit(x, y), oracle, len(set(episode)),
                              np.asarray(position), np.asarray(orientation), ridge_fit(np.asarray(state), y))
        self.cache = {}

    def mean(self, task, horizon):
        fit = self.fits.get((task, horizon))
        return fit[2][2] if fit is not None else None

    def audit(self):
        return {f"{task}/H{h}": dict(train_windows=len(fit[0]), train_episodes=fit[4])
                for (task, h), fit in sorted(self.fits.items())}

    def predict(self, ep, frame, h):
        key = ep.name, frame, h
        if key in self.cache:
            return self.cache[key]
        q = ep.orientation[frame]
        prior = ep.prior(frame)
        values = {"no_motion": np.zeros(3)}
        if prior is not None:
            values["prior_velocity_unfair"] = rotate(inverse(q), prior * h) * 1000
        fit = self.fits.get((ep.task, h))
        if fit is not None:
            x, y, blind, oracle, _, position, orientation, moving = fit
            state = features(ep, frame)
            values["task_mean"] = blind[2]
            values["blind_joint_ridge"] = ridge_predict(blind, state)
            values["state_velocity_ridge"] = ridge_predict(moving, state_features(ep, frame))
            dist = ((x - state) / blind[1]) ** 2
            # Explicit holding mismatch penalty avoids treating the binary channel as radians.
            dist[:, 6] = 4 * (x[:, 6] != state[6])
            values["nearest_train_joint"] = y[dist.sum(axis=1).argmin()]
            pose_dist = (np.linalg.norm(position - ep.position[frame], axis=1) / .01) ** 2
            pose_dist += (angle(orientation, q) / np.deg2rad(5)) ** 2 + 4 * (x[:, 6] != state[6])
            values["nearest_train_tcp_pose"] = y[pose_dist.argmin()]
            goal = ep.goal(frame)
            if oracle is not None and goal is not None:
                values["oracle_future_goal_proxy"] = ridge_predict(oracle, np.r_[state, goal * 1000])
        self.cache[key] = values
        return values


def window_scores(path, ep, frame, support, baselines):
    n = support["common"]
    target = ep.truth(frame, n)
    result = {}
    for h in HORIZONS:
        if h > n:
            continue
        scores = endpoint(path, target, h, baselines.mean(ep.task, h))
        t = target.tool[h - 1] * 1000
        p = path.tool[h - 1] * 1000
        scores["model_tool_xy_squared_mm2"] = float(np.sum((p[:2] - t[:2]) ** 2))
        scores["no_motion_tool_xy_squared_mm2"] = float(np.sum(t[:2] ** 2))
        pred_baselines = baselines.predict(ep, frame, h)
        for label, estimate in pred_baselines.items():
            scores[f"{label}_xyz_mm"] = float(np.linalg.norm(estimate - t))
            scores[f"{label}_tool_xy_mm"] = float(np.linalg.norm((estimate - t)[:2]))
            if label == "blind_joint_ridge":
                scores["blind_tool_xy_squared_mm2"] = float(np.sum((estimate[:2] - t[:2]) ** 2))
            if label in ("task_mean", "state_velocity_ridge", "prior_velocity_unfair"):
                # The same direction score for policies that cannot see. Compare the model with these, not with 50%.
                scores.update({f"{label}_{k}": v for k, v in direction(estimate[:2], t[:2]).items()
                               if k in ("same_direction", "gain")})
            if label == "state_velocity_ridge":
                scores["state_velocity_tool_xy_squared_mm2"] = float(np.sum((estimate[:2] - t[:2]) ** 2))
                scores.update({f"state_removed_{k}": v for k, v in
                               direction(p[:2] - estimate[:2], t[:2] - estimate[:2]).items()})
        goal = ep.goal(frame)
        if goal is not None and np.linalg.norm(goal[:2]) * 1000 > GOAL_MIN_MM:
            # Scoring only: the final held pose is a proxy, never a model input and never a measured hole.
            unit = goal[:2] / np.linalg.norm(goal[:2])
            scores["toward_final_pose_mm"] = float(p[:2] @ unit)
            scores["recorded_toward_final_pose_mm"] = float(t[:2] @ unit)
            if "state_velocity_ridge" in pred_baselines:
                scores["state_toward_final_pose_mm"] = float(pred_baselines["state_velocity_ridge"][:2] @ unit)
        if "nearest_train_joint" in pred_baselines:
            scores["model_to_nearest_joint_tool_xy_mm"] = float(
                np.linalg.norm((p - pred_baselines["nearest_train_joint"])[:2]))
        result[str(h)] = scores
    return result, events(path, target, n)


def episode_values(rows, get):
    by_episode = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        value = get(row)
        if value is not None:
            by_episode[row["episode"]][row["frame"]][row["seed"]].append(value)
    return {ep: np.mean([np.mean([np.mean(items, axis=0) for items in seeds.values()], axis=0)
                         for seeds in frames.values()], axis=0)
            for ep, frames in sorted(by_episode.items())}


def paired(rows, get, *, ratio=False, draws=4000):
    values = episode_values(rows, get)
    valid = [r for r in rows if get(r) is not None]
    counts = dict(rows=len(valid), observations=len({(r["episode"], r["frame"]) for r in valid}),
                  unique_observation_seeds=len({(r["episode"], r["frame"], r["seed"]) for r in valid}),
                  episodes=len(values))
    if not values:
        return counts | dict(estimate=None, ci95=None)
    a = np.asarray(list(values.values()), dtype=float)

    def estimate(means):
        if not ratio:
            return means
        return 1 - np.divide(means[..., 0], means[..., 1], out=np.full(means.shape[:-1], np.nan),
                             where=means[..., 1] > 1e-12)

    point = float(estimate(a.mean(axis=0)))
    ci = None
    if len(a) > 1 and np.isfinite(point):
        rng = np.random.default_rng(20261226)
        sampled = estimate(a[rng.integers(len(a), size=(draws, len(a)))].mean(axis=1))
        if np.isfinite(sampled).all():
            ci = np.quantile(sampled, [.025, .975]).tolist()
    return counts | dict(estimate=point if np.isfinite(point) else None, ci95=ci)


def summarize(rows, all_tasks):
    groups = {"all": rows}
    keys = sorted(set(all_tasks) | {"cranfield_converted", "siemens_converted", "vertical_insertion",
                                    "angled_insertion"} | {r["phase"] for r in rows})
    for key in keys:
        groups[key] = [r for r in rows if key in {r["task"], r["phase"], *r["task"].split("/")[:2]}]
    out = {}
    for name, group in groups.items():
        out[name] = dict(rows=len(group), episodes=len({r["episode"] for r in group}),
                         held_goal_rows=sum(r["goal_axial_mm"] is not None for r in group), horizons={})
        for h in HORIZONS:
            key = str(h)
            scored = [r for r in group if key in r["horizons"]]
            metrics = {m for r in scored for m in r["horizons"][key]}
            available = {m: episode_values(scored, lambda r: r["horizons"][key].get(m)) for m in sorted(metrics)}
            payload = {m: dict(episode_mean=float(np.mean(list(v.values()))) if v else None,
                               episodes=len(v), rows=sum(r["horizons"][key].get(m) is not None for r in scored))
                       for m, v in available.items()}

            def skill(field):
                def get(r):
                    values = r["horizons"][key]
                    return [values["model_tool_xy_squared_mm2"], values[field]] if field in values else None
                return paired(scored, get, ratio=True) if h == 15 or name == "all" else None

            support = {k: sum(r["support"][k] < h for r in group)
                       for k in ("native", "historical", "holding_segment", "common")}
            payload.update(exclusions=support, paired_skill_vs_blind=skill("blind_tool_xy_squared_mm2"),
                           paired_skill_vs_state_velocity=skill("state_velocity_tool_xy_squared_mm2"),
                           paired_skill_vs_no_motion=skill("no_motion_tool_xy_squared_mm2"))
            out[name]["horizons"][key] = payload
        if name == "all":
            out[name]["events"] = {
                k: {m: sum(r["events"].get(k, {}).get(m, 0) for r in group)
                    for m in ("onset", "onset_matches", "onset_false_positives", "reversals", "reversal_matches")}
                for k in (f"{q:g}/{m:g}" for q, m in EVENT_THRESHOLDS)}
    return out
