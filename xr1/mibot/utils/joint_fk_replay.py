"""The bounded continuation of the epoch-zero production sampler."""
import hashlib
import io
from itertools import islice
from pathlib import Path

import numpy as np
from torch.utils.data import DistributedSampler, Sampler

from mibot.utils import joint_fk_contract as c
from mibot.utils.joint_expanded_schedule import ROLES


class BoundedSampler(Sampler):
    def __init__(self, dataset, start=c.START, end=c.END, *, batch_size=c.BATCH, seed=42):
        if not (0 <= start < end <= len(dataset) and start % batch_size == end % batch_size == 0):
            raise ValueError("Invalid bounded sampler interval")
        self.base = DistributedSampler(dataset, num_replicas=1, rank=0, shuffle=True, seed=seed, drop_last=False)
        self.start, self.end = start, end

    def __len__(self):
        return self.end - self.start

    def __iter__(self):
        return islice(iter(self.base), self.start, self.end)

    def set_epoch(self, epoch):
        if epoch != 0:
            raise ValueError("Only epoch zero is qualified")


def digest_indices(x):
    return hashlib.sha256(np.asarray(x, dtype="<i8").tobytes()).hexdigest()


def build_segment(output, values, original, routes, records, candidate_path):
    p = c.parent
    p.require(p.sha(candidate_path) == c.CANDIDATE_SHA and len(values) == c.POPULATION
              and values.shape == original.shape == routes.shape and routes.dtype == np.uint8
              and (routes < len(ROLES)).all(), "Wrong schedule or route table")
    sampler = BoundedSampler(values)
    permutation = np.fromiter(sampler.base, dtype="<i8", count=len(values))
    hashes = dict(positions_sha256=digest_indices(permutation), global_indices_sha256=digest_indices(values[permutation]))
    p.require(hashes == c.PERMUTATION, "Full parent permutation drift")
    positions = np.fromiter(sampler, dtype="<i8", count=len(sampler))
    p.require(np.array_equal(positions, permutation[c.START:c.END]), "Bounded production sampler drift")
    anchors = values[positions]
    episodes = list(records.values())
    offsets = np.array([r["global_offset"] for r in episodes])
    ep = np.searchsorted(offsets, anchors, side="right") - 1
    frames = anchors - offsets[ep]
    route = routes[positions]
    replaced = anchors != original[positions]
    draws = np.column_stack((positions, anchors, ep, frames, route, replaced)).astype("<i8")
    p.require(c.START == c.PARENT_STEP * c.BATCH and len(draws) == c.STEPS * c.BATCH,
              "Draw offsets and update counters disagree")
    prefix = draws[:c.PREVIOUS_SEGMENT["draw_count"]]
    buffer = io.BytesIO()
    np.save(buffer, prefix, allow_pickle=False)
    previous = dict(draw_count=len(prefix), positions_sha256=digest_indices(prefix[:, 0]),
                    anchors_sha256=digest_indices(prefix[:, 1]), draw_array_sha256=digest_indices(prefix),
                    file_sha256=hashlib.sha256(buffer.getbuffer()).hexdigest())
    p.require(previous == c.PREVIOUS_SEGMENT, "Prior 12k continuation prefix changed")

    def identity(row):
        position, anchor, episode, frame, route_id, replacement = row.tolist()
        return dict(position=position, anchor=anchor, episode=episodes[episode]["relative_episode"],
                    frame=frame, route=ROLES[route_id], replaced=bool(replacement))

    dest = Path(output) / "segment_draws.npy"
    with dest.open("xb") as file:
        np.save(file, draws, allow_pickle=False)
    chunks = []
    for begin in range(0, len(draws), c.SAVE_EVERY * c.BATCH):
        block = draws[begin:begin + c.SAVE_EVERY * c.BATCH]
        covered = np.unique(block[:, 2])
        tasks = sorted({"/".join(episodes[i]["relative_episode"].split("/")[:-2]) for i in covered})
        chunks.append(dict(local_draw_start=begin, local_update_end=begin // c.BATCH + c.SAVE_EVERY,
                           route_counts=dict(zip(ROLES, np.bincount(block[:, 4], minlength=len(ROLES)).tolist(),
                                                 strict=True)),
                           replacements=int(block[:, 5].sum()), episodes=len(covered), tasks=tasks,
                           first_sample=identity(block[0]), last_sample=identity(block[-1])))
    proof = dict(start=c.START, end=c.END, draw_count=len(draws), loader_batches=len(draws) // c.BATCH,
                 candidate_sha256=c.CANDIDATE_SHA, previous_prefix=previous,
                 permutation=hashes, positions_sha256=digest_indices(positions), anchors_sha256=digest_indices(anchors),
                 draw_array_sha256=digest_indices(draws), file_sha256=p.sha(dest), per_2k=chunks,
                 first_batch=draws[:c.BATCH].tolist(), last_batch=draws[-c.BATCH:].tolist())
    p.require(all(proof[key] == expected for key, expected in c.SEGMENT.items()),
              "Bounded segment differs from the independently reproduced archived parent sequence")
    p.exclusive_json(Path(output) / "segment.json", proof)
    return draws
