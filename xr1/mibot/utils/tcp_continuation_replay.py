"""Train-only geometry labels and an immutable bounded view of the historical table."""
from collections import Counter
import hashlib
import json

import numpy as np

from mibot.utils import tcp_continuation_contract as c

require = c.parent.require
SEED = 20261214
HOLD_RADIUS_M = .005
STABLE_RADIUS_M = .0002
ROT_FLOOR = 2 * np.sin(np.deg2rad(.05) / 2)
XYZ_FLOOR = .00005
AUX = "_tcp_continuation"
ROUTES = ("natural", "translation", "rotation", "quiet")


def array_hash(values, dtype="<i8"):
    return hashlib.sha256(np.ascontiguousarray(values, dtype=dtype).tobytes()).hexdigest()


def task(episode):
    return "/".join(episode.split("/")[:3])


def so3_numpy(vectors):
    x, y, z = np.moveaxis(vectors, -1, 0)
    zero = np.zeros_like(x)
    skew = np.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(*x.shape, 3, 3)
    angle = np.linalg.norm(vectors, axis=-1)
    return (np.eye(3) + np.sinc(angle / np.pi)[..., None, None] * skew
            + (.5 * np.sinc(angle / (2 * np.pi)) ** 2)[..., None, None] * (skew @ skew))


def approach_axis(xyz, valid_xyz, mode, reference):
    """Use a stable terminal, directed approach only with measured support."""
    coarse = max(0, reference - 120)
    nearby = np.linalg.norm(xyz[coarse:reference + 1] - xyz[reference], axis=1) <= .015
    gaps = np.flatnonzero(~(nearby[:-1] & valid_xyz[coarse:reference]))
    start = coarse + (int(gaps[-1]) + 1 if len(gaps) else 0)
    segment = xyz[start:reference + 1]
    if len(segment) < 9:
        return np.zeros(3), "short_terminal_segment"
    displacement = segment[-1] - segment[0]
    distance = np.linalg.norm(displacement)
    arc = np.linalg.norm(np.diff(segment, axis=0), axis=1).sum()
    if distance < .00075 or distance < .55 * arc:
        return np.zeros(3), "weak_terminal_approach"
    direction = displacement / distance
    if mode == "vertical_insertion":
        if abs(direction[2]) < .9:
            return np.zeros(3), "measured_approach_not_z_aligned"
        return np.array([0., 0., 1.]), "verified_base_z"
    require(mode == "angled_insertion", f"Unknown task mode {mode}")
    centered = segment - segment.mean(axis=0)
    _, singular, vh = np.linalg.svd(centered, full_matrices=False)
    if singular[0] ** 2 < .80 * np.square(singular).sum() or abs(vh[0] @ direction) < .85:
        return np.zeros(3), "nonlinear_terminal_approach"
    axis = vh[0]
    return axis * (1 if axis @ direction >= 0 else -1), "measured_angled_axis"


def contiguous_prefix(valid):
    """Length of verified outgoing prefix, bounded by the 30-action horizon."""
    result = np.zeros(len(valid), dtype=np.int16)
    for i in range(len(valid) - 2, -1, -1):
        if valid[i]:
            result[i] = min(30, 1 + result[i + 1])
    return result


def episode_labels(obj, record, represented):
    """Independent dataset mask and physical-label audit over all episode frames."""
    name = record["relative_episode"]
    n = record["num_frames"]
    actions = np.asarray(obj["actions"]["semantic"], dtype=np.float64)
    prop = obj["proprios"]
    xyz = np.asarray(prop["tcp_pos"], dtype=np.float64)
    orientation = so3_numpy(np.asarray(prop["tcp_rotvec"], dtype=np.float64))
    grip = np.asarray(prop["gripper"], dtype=np.float64).reshape(-1)
    require(actions.shape == (n, 7) and xyz.shape == (n, 3) and grip.shape == (n,) and orientation.shape == (n, 3, 3)
            and np.isfinite(actions).all() and np.isfinite(xyz).all() and np.isfinite(orientation).all(),
            f"Malformed train geometry: {name}")
    valid_xyz = np.ones(n, dtype=bool)
    valid_xyz[record["invalid_action_indices"]] = False
    require(not valid_xyz[-1], f"Historical terminal mask missing: {name}")
    # The converter copies an action to the next ORIGINAL reference, not
    # necessarily the next RETAINED JSON row. Never compare across a gap.
    provenance = obj["xr1_export"]
    refs = np.asarray(provenance["reference_indices"])
    targets = np.asarray(provenance["action_target_reference_indices"])
    require(refs.shape == targets.shape == (n,) and refs.dtype.kind in "iu" and targets.dtype.kind in "iu"
            and np.all(np.diff(refs) > 0) and np.array_equal(targets, refs + 1),
            f"Malformed original reference provenance: {name}")
    consecutive = targets[:-1] == refs[1:]
    require(np.isin(grip, [0, 1]).all() and np.array_equal(actions[:-1, 6][consecutive], grip[1:][consecutive]),
            f"Target gripper must equal next measured binary gripper: {name}")
    rises = np.flatnonzero((grip[:-1] == 0) & (grip[1:] == 1))
    require(len(rises) == 1 and np.all(grip[rises[0] + 1:] == 1),
            f"Unique stable measured release changed: {name}")
    last_held = int(rises[0])
    require(last_held == record["release_frame"] or
            (not consecutive[last_held] and record["release_frame"] == last_held + 1),
            f"Historical action release and measured release disagree without a reference gap: {name}")
    grasp = np.flatnonzero(grip[:last_held + 1] == 1)
    first_held = int(grasp[-1] + 1) if len(grasp) else 0
    valid_xyz[:-1] &= consecutive
    ids = np.flatnonzero(valid_xyz)
    require(np.max(np.linalg.norm(actions[ids, :3] - (xyz[ids + 1] - xyz[ids]), axis=-1),
                   initial=0) <= .00005, f"Unmasked translation differs from consecutive base poses: {name}")
    increments = so3_numpy(actions[:, 3:6])
    rotation_error = np.linalg.norm(increments[:-1] @ orientation[:-1] - orientation[1:], axis=(1, 2))
    mismatches = consecutive & (rotation_error > 2e-4)
    valid_rot = np.r_[consecutive & ~mismatches, False]
    # Preserve the historical flow/choice/score mask; these are NEW geometry-only masks.
    # A rare mismatching consecutive rotation cannot supply a measured endpoint.
    # A population-level bound below prevents silently accepting a frame/convention error.
    xyz_prefix, rot_prefix = contiguous_prefix(valid_xyz), contiguous_prefix(valid_rot)
    gap_ids = np.flatnonzero(~consecutive)
    bad_ids = np.flatnonzero(mismatches)
    all_bad = np.flatnonzero(rotation_error > 2e-4)
    audit = dict(reference_gap_rows=gap_ids.tolist(), consecutive_rotation_mismatch_rows=bad_ids.tolist(),
                 raw_rotation_mismatch_rows=all_bad.tolist(), historical_invalid_rows=record["invalid_action_indices"],
                 gap_rotation_mismatch_rows=np.flatnonzero(~consecutive & (rotation_error > 2e-4)).tolist(),
                 max_consecutive_rotation_frobenius=float(rotation_error[consecutive].max(initial=0)),
                 max_raw_rotation_frobenius=float(rotation_error.max(initial=0)),
                 verified_rotation_rows=int(valid_rot.sum()), verified_translation_rows=int(valid_xyz.sum()),
                 consecutive_rows=int(consecutive.sum()),
                 mismatch_details=[dict(row=int(i), source_reference=int(refs[i]),
                                        action_target_reference=int(targets[i]), next_retained_reference=int(refs[i+1]),
                                        frobenius=float(rotation_error[i])) for i in all_bad])
    require(valid_rot.sum() >= .95 * (n - 1), f"Too much unverified rotation in {name}: {audit}")

    stable = np.linalg.norm(xyz[:last_held + 1] - xyz[last_held], axis=1) <= STABLE_RADIUS_M
    gaps = np.flatnonzero(~(stable[:-1] & valid_xyz[:last_held]))
    reference = max(first_held, int(gaps[-1]) + 1 if len(gaps) else 0)
    stable_release = last_held - reference >= 2
    mode = name.split("/")[1]
    axis, axis_kind = (approach_axis(xyz, valid_xyz, mode, reference) if stable_release
                       else (np.zeros(3), "unstable_pre_release_pose"))
    distances = np.linalg.norm(xyz - xyz[reference], axis=1)
    near = np.zeros(n, dtype=bool)
    h8 = np.full(n, np.nan)
    held = np.zeros(n, dtype=bool)
    scales = {}
    delta = np.vstack((np.zeros((1, 3)), actions[:, :3].cumsum(axis=0)))
    for h in c.HORIZONS:
        starts = np.arange(n - h)
        ends = starts + h
        xyz_ok = (xyz_prefix[starts] >= h) & represented[starts]
        rot_ok = (rot_prefix[starts] >= h) & represented[starts]
        moves = np.linalg.norm(delta[ends] - delta[starts], axis=-1)
        # Rotation scale uses demonstrated action increments, independently of measured orientations.
        composed = increments[starts]
        for offset in range(1, h):
            composed = increments[starts + offset] @ composed
        chord = np.linalg.norm(composed - np.eye(3), axis=(1, 2)) / np.sqrt(2)
        scales[h] = (moves[xyz_ok], chord[rot_ok])
        if h == 8:
            h8[starts[xyz_ok]] = moves[xyz_ok]
            held[starts] = xyz_ok & (starts >= first_held) & (ends <= last_held)
            near[starts] = stable_release & held[starts] & rot_ok & (distances[starts] <= HOLD_RADIUS_M)
    return near, held, h8, axis, distances, scales, dict(
        first_held=int(first_held), pre_release=int(last_held), stable_reference=int(reference),
        stable=bool(stable_release), axis_kind=axis_kind, eligible=int(near.sum()), held_h8=int(held.sum()),
        unscheduled_source_frames=int((~represented[:-1]).sum()), rotation_audit=audit), xyz_prefix, rot_prefix


def quotas(weights, total):
    """Largest remainder after assigning one draw to each available task group."""
    require(total >= len(weights) and bool(weights), "Insufficient target draws for task coverage")
    size = sum(weights.values())
    raw = {name: (total - len(weights)) * count / size for name, count in weights.items()}
    rounded = {name: int(q) + 1 for name, q in raw.items()}
    for name in sorted(raw, key=lambda k: (-(raw[k] % 1), k))[:total - sum(rounded.values())]:
        rounded[name] += 1
    return rounded


def targeted_draws(pool, episodes, groups, old_groups, quiet, total):
    rng = np.random.default_rng(SEED)
    parts = []
    support = {}
    for group in old_groups:
        candidates = pool[groups[episodes[pool]] == group]
        n_ep = len(np.unique(episodes[candidates]))
        counts = {stratum: len(np.unique(episodes[candidates[quiet[candidates] == stratum]]))
                  for stratum in (False, True)}
        support[group] = dict(episodes=n_ep, active_episodes=counts[False], quiet_episodes=counts[True],
                              eligible=n_ep >= 3 and max(counts.values()) >= 2)
    # Keep every ordinary draw. Allocate the dedicated route only to supported
    # groups/strata, never invent a near anchor or oversample a single episode.
    eligible = {group: weight for group, weight in old_groups.items() if support[group]["eligible"]}
    require(bool(eligible), "No task group supports a defensible dedicated near-release route")
    allocation = quotas(eligible, total)
    for group, quota in allocation.items():
        candidates = pool[groups[episodes[pool]] == group]
        info = support[group]
        n_quiet = ((quota + 2) // 4 if info["active_episodes"] >= 2 and info["quiet_episodes"] >= 2
                   else quota if info["quiet_episodes"] >= 2 else 0)
        info.update(target_draws=quota, quiet_draws=n_quiet, active_draws=quota - n_quiet)
        for stratum, count in ((False, quota - n_quiet), (True, n_quiet)):
            if not count:
                continue
            ids = candidates[quiet[candidates] == stratum]
            available = np.unique(episodes[ids])
            require(len(available) >= 2, f"Unsupported stratum selected: {group} quiet={stratum}")
            # Equal episode cycling within each stratum bounds dominance even with replacement.
            order = np.resize(rng.permutation(available), count)
            for ep in available:
                draws = int(np.count_nonzero(order == ep))
                population = ids[episodes[ids] == ep]
                cycles, remainder = divmod(draws, len(population))
                parts.extend(rng.permutation(population) for _ in range(cycles))
                parts.append(rng.permutation(population)[:remainder])
    result = np.concatenate(parts)
    require(len(result) == total, "Targeted allocation length drift")
    return rng.permutation(result), support


def interleave(epoch1, targeted_positions):
    require(len(targeted_positions) * 4 <= len(epoch1), "Ordinary draw population depleted")
    output = np.empty((len(targeted_positions), 5), dtype="<i8")
    output[:, :4] = epoch1[:len(targeted_positions) * 4].reshape(-1, 4)
    output[:, 4] = targeted_positions
    return output.reshape(-1)


def epoch_permutation(values, epoch):
    from torch.utils.data import DistributedSampler

    sampler = DistributedSampler(values, num_replicas=1, rank=0, shuffle=True, seed=42, drop_last=False)
    sampler.set_epoch(epoch)
    return np.fromiter(sampler, dtype="<i8", count=len(values))


def verify_draws(draws, epoch1, rep, indices, near):
    require(draws.shape == (c.DRAWS,) and draws.dtype == np.dtype("<i8")
            and int(draws.min()) >= 0 and int(draws.max()) < len(indices) == c.POPULATION,
            "Wrong bounded replay dimensions or positions")
    blocks = draws.reshape(-1, 5)
    targets = indices[blocks[:, 4]]
    require(np.array_equal(blocks[:, :4].reshape(-1), epoch1[:4 * len(blocks)])
            and np.array_equal(rep[targets], blocks[:, 4]) and near[targets].all(),
            "Draw order or near-release representative changed")


def prepare(train, values, records, inventory, output):
    n = sum(r["num_frames"] for r in records)
    representative = np.full(n, len(values), dtype="<i8")
    np.minimum.at(representative, values, np.arange(len(values)))
    represented = representative < len(values)
    ids = np.repeat(np.arange(len(records)), [r["num_frames"] for r in records])
    groups = np.array([task(r["relative_episode"]) for r in records])
    near, held = np.zeros(n, bool), np.zeros(n, bool)
    nets, axes, proximity = np.full(n, np.nan), np.zeros((n, 3)), np.zeros(n)
    xyz_prefixes, rot_prefixes = np.zeros(n, np.int16), np.zeros(n, np.int16)
    distributions = {h: ([], []) for h in c.HORIZONS}
    episodes = []
    verified = {row["episode"]: row["sha256"] for row in inventory}
    for record in records:
        name = record["relative_episode"]
        path = (train / name).resolve(strict=True)
        require(path.is_relative_to(train.resolve()), f"Geometry input escaped train: {name}")
        start = record["global_offset"]
        segment = slice(start, start + record["num_frames"])
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == verified[name], f"Train JSON drift during geometry audit: {name}")
        selected, held_h8, h8, axis, distance, scales, meta, xp, rp = episode_labels(
            json.loads(raw), record, represented[segment])
        near[segment], held[segment] = selected, held_h8
        nets[segment], axes[segment], proximity[segment] = h8, axis, distance
        xyz_prefixes[segment], rot_prefixes[segment] = xp, rp
        episodes.append(dict(episode=name, task=task(name), **meta))
        for h, (translations, rotations) in scales.items():
            distributions[h][0].append(translations)
            distributions[h][1].append(rotations)
    audits = [row["rotation_audit"] for row in episodes]
    consecutive_rows = sum(row["consecutive_rows"] for row in audits)
    mismatch_rows = sum(len(row["consecutive_rotation_mismatch_rows"]) for row in audits)
    gap_rows = sum(len(row["reference_gap_rows"]) for row in audits)
    audit_summary = dict(consecutive_rows=consecutive_rows, consecutive_rotation_mismatch_rows=mismatch_rows,
                         reference_gap_rows=gap_rows, verified_rotation_rows=sum(row["verified_rotation_rows"] for row in audits),
                         raw_rotation_mismatch_rows=sum(len(row["raw_rotation_mismatch_rows"]) for row in audits),
                         geometry_only_prefixes=True, historical_flow_masks_unchanged=True)
    c.parent.exclusive_json(output / "rotation_reference_audit.json", dict(summary=audit_summary, episodes=episodes))
    require(consecutive_rows > 0 and mismatch_rows <= .001 * consecutive_rows,
            f"Rotation mismatch exceeds 0.1% of consecutive training references: {audit_summary}")
    pool = np.flatnonzero(near)
    c.parent.exclusive_json(output / "geometry_eligibility.json", dict(
        eligible_anchors=len(pool), eligible_episodes=len(np.unique(ids[pool])), per_episode=episodes,
        per_task={str(group): int((groups[ids[pool]] == group).sum()) for group in np.unique(groups)}))
    require(len(pool) >= 255 and len(np.unique(ids[pool])) >= 32,
            f"Insufficient near-release geometry: {len(pool)} anchors across {len(np.unique(ids[pool]))} episodes")
    q25_near = float(np.quantile(nets[pool], .25))
    q25_held = float(np.quantile(nets[held], .25))
    near_quiet = near & (nets <= q25_near)
    quiet = held & (nets <= q25_held)
    axis_ok = np.linalg.norm(axes, axis=1) > 0
    availability = {}
    for group in np.unique(groups):
        local = pool[groups[ids[pool]] == group]
        available = local[axis_ok[local]]
        availability[str(group)] = dict(anchors=len(local), axis=len(available),
                                        axis_episodes=len(np.unique(ids[available])))
        # Directional supervision requires a measured axis; unsupported anchors
        # retain the existing isotropic alignment fallback, recorded below.
    groups_old = Counter(groups[ids[values]].tolist())
    target, target_support = targeted_draws(pool, ids, groups, groups_old, near_quiet, c.DRAWS // 5)
    c.parent.exclusive_json(output / "target_support.json", target_support)
    require(len(np.unique(ids[target])) >= 32 and near_quiet[target].any() and (~near_quiet[target]).any(),
            "Dedicated route lacks global episode or quiet/active support")
    epoch1 = epoch_permutation(values, 1)
    draws = interleave(epoch1, representative[target])
    verify_draws(draws, epoch1, representative, values, near)
    calibration = {}
    for h, (xyz, rot) in distributions.items():
        xyz, rot = np.concatenate(xyz), np.concatenate(rot)
        calibration[str(h)] = dict(xyz=max(XYZ_FLOOR, float(np.quantile(xyz, .75))),
                                   rotation=max(ROT_FLOOR, float(np.quantile(rot, .75))),
                                   xyz_count=len(xyz), rotation_count=len(rot))
    # Waypoints H2/4/6/7 use the next calibrated horizon's scales.
    fields = np.column_stack((near, quiet, np.where(near[:, None], axes, 0), near_quiet,
                              xyz_prefixes, rot_prefixes)).astype("<f4")
    np.save(output / "draws.npy", draws, allow_pickle=False)
    np.save(output / "anchor_fields.npy", fields, allow_pickle=False)
    np.save(output / "epoch1.npy", epoch1, allow_pickle=False)
    np.save(output / "draw_global.npy", values[draws].astype("<i8"), allow_pickle=False)
    # The historical builder's first RNG call returns the position permutation.
    # This reconstructs route membership, including replacement draws equal to a natural draw.
    replaced = np.random.default_rng(20261117).permutation(len(values))
    route = np.zeros(len(values), dtype=np.int8)
    width = int(.1 * len(values))
    for label in (1, 2, 3):
        route[replaced[(label - 1) * width:label * width]] = label

    def coverage(positions, targeted):
        identities = values[positions]
        ep_counts = np.bincount(ids[targeted], minlength=len(records))
        return dict(first_positions=positions[:c.BATCH].tolist(), last_positions=positions[-c.BATCH:].tolist(),
                    first_globals=identities[:c.BATCH].tolist(), last_globals=identities[-c.BATCH:].tolist(),
                    ordinary_routes=dict(zip(ROUTES, np.bincount(route[positions.reshape(-1, 5)[:, :4].ravel()],
                                                                 minlength=4).tolist(), strict=True)),
                    target_episodes={r["relative_episode"]: int(count)
                                     for r, count in zip(records, ep_counts, strict=True) if count},
                    target_tasks=dict(Counter(groups[ids[targeted]].tolist())),
                    target_unique=len(np.unique(targeted)), target_repeats=len(targeted) - len(np.unique(targeted)),
                    target_quiet=int(near_quiet[targeted].sum()), target_active=int((~near_quiet[targeted]).sum()),
                    axis_fallback_fraction=float((~axis_ok[targeted]).mean()),
                    proxy_distance_m=np.quantile(proximity[targeted], [0, .25, .50, .90, 1]).tolist(),
                    target_group_max_episode={group: int(ep_counts[groups == group].max())
                                              for group in set(groups[ids[targeted]])})

    blocks = []
    for start in range(0, c.DRAWS, c.BATCH * c.SAVE):
        end = start + c.BATCH * c.SAVE
        blocks.append(dict(first_step=start // c.BATCH + 1, last_step=end // c.BATCH,
                           **coverage(draws[start:end], target[start // 5:end // 5])))
    return dict(population=len(values), draws=len(draws), epoch=1, seed=42, target_seed=SEED,
                epoch1_position_sha256=array_hash(epoch1), epoch1_global_sha256=array_hash(values[epoch1]),
                position_sha256=array_hash(draws), global_sha256=array_hash(values[draws]),
                fields_sha256=array_hash(fields, "<f4"), quiet_held_q25_h8_m=q25_held, quiet_near_q25_h8_m=q25_near,
                quiet_held_pool=int(quiet.sum()), quiet_near_pool=int(near_quiet.sum()), eligible_pool=len(pool),
                held_h8_population=int(held.sum()), scales=calibration,
                scale_population="unique represented train anchors, independent contiguous XYZ and SO3 eligibility",
                release_proxy="first pose in stable last-held suffix, 5mm anchor distance",
                axis_availability=availability, target_support=target_support, rotation_reference_audit=audit_summary,
                source_episodes=episodes, blocks=blocks,
                historical_task_groups=dict(groups_old),
                **coverage(draws, target))
