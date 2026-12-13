"""Untrimmed Muon48 index mapping and explicit replacement proposals."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mibot.utils import tcp_expanded_contract as shared
from mibot.utils.doosan_joint_validity import JointValidityPlan, scheduled_coverage

MANIFEST_SHA = "e991a00f1f9b94e57ed4fbc3fec7735c88732f44589ba481feba62c9961f6c66"
INVENTORY_FILE_SHA = "1c2f8b07c702b4367aecfc33ef769aa20f872bb9cd8cb4402acd7d6fccf0a55a"
BUILDER_SOURCE_MANIFEST_SHA = "b6fc85e44b16d320056491eab9c6a45fe3524b4d44607377f8cdbe5971d7bf23"
ROUTE_COUNTS = {"natural": 811173, "translation": 115881, "rotation": 115881, "quiet": 115881}
ROLES = tuple(ROUTE_COUNTS)


@dataclass
class JointSchedule:
    records: dict
    indices: np.ndarray

    @property
    def rows(self):
        return sum(record["num_frames"] for record in self.records.values())


def load_original(directory, archived, source_manifest):
    directory, archived = Path(directory), Path(archived)
    source_manifest = Path(source_manifest)
    shared.require(shared.sha(archived) == INVENTORY_FILE_SHA
                   and shared.sha(source_manifest) == BUILDER_SOURCE_MANIFEST_SHA, "Archived train inventory changed")
    path = directory / "motion_focus_manifest.json"
    shared.require(shared.sha(path) == MANIFEST_SHA, "Original untrimmed schedule manifest differs")
    meta = shared.read(path)
    original = meta["train_episode_records"]
    shared.require(original == shared.read(source_manifest)["train_episode_records"]
                   and not meta.get("training_dataset_view") and not meta.get("boundary_trim"),
                   "Original sampler episode records or train view differ")
    archived_rows = shared.read(archived)
    records, offset, anomalies, ends = {}, 0, 0, []
    for row, proof in zip(original, archived_rows, strict=True):
        name, n = row["relative_episode"], row["num_frames"]
        invalid = row["invalid_action_indices"]
        shared.require(name not in records and (name, n, offset) == (
            proof["relative_episode"], proof["num_frames"], proof["global_offset"])
            and row["global_offset"] == offset and n - 1 in invalid and len(set(invalid)) == len(invalid)
            and len(invalid) == proof["invalid_action_rows"] and all(0 <= i < n for i in invalid)
            and n > 1, "Archived episode offsets/anomaly inventory disagree")
        records[name] = dict(row, episode_json_sha256=proof["sha256"], first_keep=0, end_exclusive=n)
        offset += n
        ends.append(offset - 1)
        anomalies += len(invalid) - 1
    sampling = meta["sampling"]
    shared.require((len(records), offset, anomalies) == (255, 289703, 27)
                   and (sampling["samples"], sampling["steps"], sampling["batch_size"], sampling["world_size"],
                        sampling["seed"], sampling["sample_schedule_sha256"])
                   == (shared.STEPS * shared.BATCH, shared.STEPS, shared.BATCH, 1, 42, shared.SCHEDULE_SHA),
                   "Original population or schedule contract differs")
    array = directory / "sample_global_indices.npy"
    shared.require(shared.sha(array) == shared.SCHEDULE_SHA, "Original schedule array hash differs")
    values = np.load(array, allow_pickle=False)
    shared.require(values.dtype == np.dtype("<i4") and values.shape == (sampling["samples"],)
                   and 0 <= values.min() <= values.max() < offset and not np.isin(values, ends).any(),
                   "Original schedule does not index nonterminal anchors")
    values.setflags(write=False)
    return JointSchedule(records, values)


def valid_draws(validity, indices):
    return validity.observation[indices] & validity.joint[indices]


def eligibility(validity, plan, anomalies):
    return scheduled_coverage(plan, validity, anomalies)


def make_proposal(values, available, natural, groups, pools, selected_positions, *, reproduced_exact,
                  quotas=ROUTE_COUNTS, seed=2026121201):
    """Preserve historical TCP route and task-group sampling, with an explicit identity."""
    shared.require(reproduced_exact, "Historical schedule reproduction differs; no candidate generated")
    roles = np.zeros(len(values), dtype=np.uint8)
    used = 0
    for i, role in enumerate(ROLES[1:], 1):
        quota = quotas[role]
        roles[selected_positions[used:used + quota]] = i
        used += quota
    shared.require(dict(zip(ROLES, np.bincount(roles, minlength=4).tolist(), strict=True)) == quotas,
                   "Historical sampler route quotas differ")
    candidate = values.copy()
    positions = np.flatnonzero(~available[values])
    changes = []
    rng = np.random.default_rng(seed)
    # Natural has the same task-group population as the original nonterminal stream.
    role_pools = {"natural": {group: np.unique(natural[groups == group]) for group in np.unique(groups)}, **pools}
    for i, route in enumerate(ROLES):
        route_pos = positions[roles[positions] == i]
        for group in np.unique(groups[route_pos]):
            subset = route_pos[groups[route_pos] == group]
            pool = np.asarray(role_pools[route].get(str(group), []), dtype=np.int64)
            eligible = pool[available[pool]]
            shared.require(len(eligible), f"No eligible anchor in historical TCP stratum {route}/{group}")
            candidate[subset] = eligible[rng.integers(len(eligible), size=len(subset))]
            changes.extend(dict(position=int(pos), before=int(values[pos]), after=int(candidate[pos]),
                                route=route, task_group=str(group), before_eligible=False, after_eligible=True)
                           for pos in subset)
    shared.require(available[candidate].all()
                   and np.array_equal(candidate[available[values]], values[available[values]]),
                   "Replacement changed a valid original draw or left an unusable anchor")
    return candidate, roles, dict(
        kind="invalid_positions_only", original_position_route_verified=True, seed=seed, route_counts=quotas,
        unchanged_draw_positions=int(np.sum(candidate == values)), proposals=sorted(changes, key=lambda x: x["position"]),
        status="REVIEW_REQUIRED", strata="historical_tcp_defined",
    )


def load_validity(path, digest, rows):
    return JointValidityPlan.load(path, digest, rows=rows)
