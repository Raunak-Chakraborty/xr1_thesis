"""Deterministic, model-blind natural matching and paired factorial diagnostics."""
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from artifacts import digest, require
from geometry import angle
from scoring import direction


RULES = dict(stride=5, joint_rad=.12, tcp_mm=8., orientation_deg=8., prior_mm_per_frame=.25,
             contrast_mm=.5, same_mm=.15, max_per_episode_pair=8, max_per_task=24,
             held_only=True, prior_lag=3, short_gap_frames=5, max_short_gap_per_task=1)
H = 15
BASE_CONDITIONS = ("AA", "BB", "AB", "BA", "AB_wrist", "BA_wrist", "AB_external", "BA_external")
PROBES = ("A_black", "B_black", "A_state_mask", "B_state_mask", "A_shift", "B_shift")
NULL = "AA_identical"
WITHIN = dict(stride=5, min_separation_frames=30, contrast_mm=.5, max_velocity_explained_mm=.25, axial_mm=10.,
              tcp_mm=20., orientation_deg=8., max_per_episode=2)
SEEDS = dict(contrast=8, episode_contrast=4, same_correction=4, short_gap=2)
GAIN_KINDS = ("contrast", "episode_contrast")


def conditions(kind):
    """The only definition of which cells a pair kind runs, and in which order."""
    if kind == "episode_contrast":
        return ("AA", "BB", "AB", "BA", "AB_wrist", "BA_wrist", NULL)
    return BASE_CONDITIONS + (PROBES if kind == "contrast" else ()) + (NULL,)


def stable_seed(*parts):
    return int(digest(parts)[:8], 16) & 0x7fffffff


def ref(ep, frame):
    return dict(episode_relative=ep.name, frame_index=int(frame),
                prompt_seed=stable_seed("natural-prompt", ep.name, int(frame)))


def compatible(a, fa, b, fb):
    d = dict(joint_rad=float(np.linalg.norm(a.joints[fa] - b.joints[fb])),
             tcp_mm=float(np.linalg.norm(a.position[fa] - b.position[fb]) * 1000),
             orientation_deg=float(np.degrees(angle(a.orientation[fa], b.orientation[fb]))),
             prior_mm_per_frame=float(np.linalg.norm(a.prior(fa) - b.prior(fb)) * 1000),
             recorded_joint_velocity_distance=float(np.linalg.norm(a.joint_velocity[fa] - b.joint_velocity[fb])))
    return d


def target_difference(a, fa, b, fb):
    """Difference of the two lateral motions, each in its own observed tool frame.

    One shared frame would turn axial motion into a false lateral contrast when A and B are tilted differently.
    """
    return (b.truth(fb, H).tool[-1, :2] - a.truth(fa, H).tool[-1, :2]) * 1000


def velocity_explained(a, fa, b, fb):
    """Lateral H15 difference in mm that extrapolating the measured past motion already predicts."""
    return float(np.linalg.norm((b.tool_velocity(fb) - a.tool_velocity(fa))[:2]) * H * 1000)


def plan_within(by_name):
    """Two moments of one episode with different recorded corrections that past velocity does not explain."""
    accepted = []
    for ep in sorted(by_name.values(), key=lambda e: e.name):
        frames = [f for f in range(0, len(ep.grip), WITHIN["stride"])
                  if not ep.grip[f] and ep.held_length[f] >= H and ep.goal(f) is not None and ep.prior(f) is not None]
        if len(frames) < 2:
            continue
        lateral = np.array([ep.truth(f, H).tool[-1, :2] for f in frames]) * 1000
        velocity = np.array([ep.tool_velocity(f)[:2] for f in frames]) * H * 1000
        axial = np.array([ep.goal(f)[2] for f in frames]) * 1000
        rows = np.asarray(frames)
        found = []
        for i, fa in enumerate(frames):
            distances = dict(
                axial_mm=np.abs(axial - axial[i]), tcp_mm=np.linalg.norm(ep.position[rows] - ep.position[fa], axis=1) * 1000,
                orientation_deg=np.degrees(angle(ep.orientation[rows], ep.orientation[fa])),
                velocity_explained_mm=np.linalg.norm(velocity - velocity[i], axis=1))
            limits = {k: WITHIN[k] for k in ("axial_mm", "tcp_mm", "orientation_deg")} | dict(
                velocity_explained_mm=WITHIN["max_velocity_explained_mm"])
            mask = (rows - fa >= WITHIN["min_separation_frames"]) & (
                np.linalg.norm(lateral - lateral[i], axis=1) >= WITHIN["contrast_mm"])
            for key, limit in limits.items():
                mask &= distances[key] <= limit
            penalty = sum(distances[key] / limit for key, limit in limits.items())
            found.extend((float(penalty[k]), fa, frames[k]) for k in np.flatnonzero(mask))
        used = []
        for _, fa, fb in sorted(found):
            if any(abs(f - g) < WITHIN["min_separation_frames"] for f in (fa, fb) for g in used):
                continue
            distances = compatible(ep, fa, ep, fb) | dict(
                axial_mm=float(abs(ep.goal(fa)[2] - ep.goal(fb)[2]) * 1000),
                velocity_explained_mm=velocity_explained(ep, fa, ep, fb))
            accepted.append(pair_record("episode_contrast", "within_episode", ep, fa, ep, fb,
                                        target_difference(ep, fa, ep, fb).tolist(), distances))
            used += [fa, fb]
            if len(used) == 2 * WITHIN["max_per_episode"]:
                break
    return dict(schema="within-episode-v1", rules=WITHIN, pairs=accepted,
                episodes=len({p["a"]["episode_relative"] for p in accepted}),
                by_task=dict(Counter(p["task"] for p in accepted)))


def pair_record(kind, tier, a, fa, b, fb, delta, distances):
    pair_id = digest([tier, kind, a.name, fa, b.name, fb])[:20]
    seeds = [stable_seed(pair_id, repeat) for repeat in range(SEEDS[kind])]
    require(len(set(seeds)) == len(seeds), "Natural noise seed collision")
    return dict(id=pair_id, kind=kind, tier=tier, task=a.task, phase=a.phase(fa), a=ref(a, fa), b=ref(b, fb),
                target_difference_mm=delta, target_norm_mm=float(np.linalg.norm(delta)), distances=distances,
                target_a_lateral_mm=float(np.linalg.norm(a.truth(fa, H).tool[-1, :2]) * 1000),
                target_b_lateral_mm=float(np.linalg.norm(b.truth(fb, H).tool[-1, :2]) * 1000), seeds=seeds)


def plan_pairs(by_name, *, tier="strict"):
    rules = RULES if tier == "strict" else RULES | dict(joint_rad=.25, tcp_mm=20., orientation_deg=12.)
    groups = defaultdict(list)
    for ep in by_name.values():
        groups[ep.task].append(ep)
    accepted, details = [], {}
    for task, group in sorted(groups.items()):
        counters = Counter()
        starts = {}
        for ep in sorted(group, key=lambda e: e.name):
            starts[ep.name] = []
            for f in range(0, len(ep.grip), rules["stride"]):
                if not ep.grip[f] and ep.held_length[f] >= H and ep.goal(f) is not None and ep.prior(f) is not None:
                    starts[ep.name].append(f)
                else:
                    counters["ineligible_starts"] += 1
        counters["eligible_starts"] = sum(map(len, starts.values()))
        candidates = defaultdict(list)

        def keep(a, fa, b, fb, kind, delta, distances):
            penalty = sum(value / rules[k] for k, value in distances.items() if k in rules)
            candidates[kind, a.name, b.name].append((penalty, a.name, fa, b.name, fb, delta.tolist(), distances))
            counters[f"eligible_{kind}"] += 1

        for a, b in combinations(sorted(group, key=lambda e: e.name), 2):
            fb = np.array(starts[b.name], dtype=int)
            if not len(fb):
                continue
            b_phase = np.array([b.phase(f) for f in fb])
            b_prior = np.array([b.prior(f) for f in fb])
            for fa in starts[a.name]:
                same_phase = b_phase == a.phase(fa)
                joint = np.linalg.norm(b.joints[fb] - a.joints[fa], axis=1)
                tcp = np.linalg.norm(b.position[fb] - a.position[fa], axis=1) * 1000
                rot = np.degrees(angle(b.orientation[fb], a.orientation[fa]))
                prior = np.linalg.norm(b_prior - a.prior(fa), axis=1) * 1000
                mask = same_phase.copy()
                for key, values in (("joint_rad", joint), ("tcp_mm", tcp),
                                    ("orientation_deg", rot), ("prior_mm_per_frame", prior)):
                    counters[f"excluded_{key}"] += int(np.sum(mask & (values > rules[key])))
                    mask &= values <= rules[key]
                counters["excluded_phase"] += int(np.sum(~same_phase))
                for i in np.flatnonzero(mask):
                    delta = target_difference(a, fa, b, int(fb[i]))
                    norm = np.linalg.norm(delta)
                    if norm >= rules["contrast_mm"]:
                        kind = "contrast"
                    elif norm <= rules["same_mm"]:
                        kind = "same_correction"
                    else:
                        counters["excluded_contrast_gap"] += 1
                        continue
                    keep(a, fa, b, int(fb[i]), kind, delta,
                         dict(joint_rad=float(joint[i]), tcp_mm=float(tcp[i]), orientation_deg=float(rot[i]),
                              prior_mm_per_frame=float(prior[i]),
                              recorded_joint_velocity_distance=float(np.linalg.norm(
                                  a.joint_velocity[fa] - b.joint_velocity[fb[i]]))))
        for a in group:
            frames = set(starts[a.name])
            for fa in sorted(frames):
                fb = fa + rules["short_gap_frames"]
                if fb not in frames or a.phase(fa) != a.phase(fb) or not a.links[fa:fb].all():
                    continue
                d = compatible(a, fa, a, fb)
                delta = target_difference(a, fa, a, fb)
                if all(value <= rules[key] for key, value in d.items() if key in rules) and np.linalg.norm(delta) <= rules["same_mm"]:
                    keep(a, fa, a, fb, "short_gap", delta, d)
        for kind in ("contrast", "same_correction", "short_gap"):
            shortlisted = []
            for (bucket, _, _), records in candidates.items():
                if bucket == kind:
                    shortlisted.extend(sorted(records)[:rules["max_per_episode_pair"]])
            used = set()
            count = 0
            for _, an, fa, bn, fb, delta, distances in sorted(shortlisted):
                if (an, fa) in used or (bn, fb) in used:
                    continue
                a, b = by_name[an], by_name[bn]
                accepted.append(pair_record(kind, tier, a, fa, b, fb, delta, distances | dict(
                    velocity_explained_mm=velocity_explained(a, fa, b, fb))))
                used.update(((an, fa), (bn, fb)))
                count += 1
                if count == rules["max_short_gap_per_task" if kind == "short_gap" else "max_per_task"]:
                    break
            counters[f"selected_{kind}"] = count
        task_pairs = [p for p in accepted if p["task"] == task]
        def ranges(items):
            if not items:
                return None
            return dict(min=float(np.min(items)), median=float(np.median(items)), max=float(np.max(items)))

        per_kind = {}
        for kind in ("contrast", "same_correction", "short_gap"):
            population = [p for p in task_pairs if p["kind"] == kind]
            per_kind[kind] = dict(
                episodes=len({p[side]["episode_relative"] for p in population for side in ("a", "b")}),
                contrast_mm=ranges([p["target_norm_mm"] for p in population]),
                target_lateral_a_mm=ranges([p["target_a_lateral_mm"] for p in population]),
                target_lateral_b_mm=ranges([p["target_b_lateral_mm"] for p in population]),
                distances={k: ranges([p["distances"][k] for p in population]) for k in
                           ("joint_rad", "tcp_mm", "orientation_deg", "prior_mm_per_frame",
                            "recorded_joint_velocity_distance")},
                phase_counts=dict(Counter(p["phase"] for p in population)))
        details[task] = dict(available_episodes=len(group), counts=dict(counters), groups=per_kind)

    return dict(schema="natural-matching-v1", tier=tier, rules=rules, pairs=accepted, by_task=details)


def gains(aa, ab, ba, bb, target, *, allow_gain=True):
    aa, ab, ba, bb, target = map(np.asarray, (aa, ab, ba, bb, target))
    components = dict(image_at_a=ab - aa, image_at_b=bb - ba, state_at_a=ba - aa,
                      state_at_b=bb - ab, image_reverse_at_a=aa - ab, image_reverse_at_b=ba - bb,
                      interaction=bb - ba - ab + aa, image=(ab - aa + bb - ba) / 2,
                      state=(ba - aa + bb - ab) / 2)
    result = dict(target_norm_mm=float(np.linalg.norm(target)))
    for name, vector in components.items():
        result[name] = dict(response_mm=float(np.linalg.norm(vector)), vector_mm=vector.tolist())
        if allow_gain:
            result[name].update(direction(vector, -target if "reverse" in name else target))
    return result
