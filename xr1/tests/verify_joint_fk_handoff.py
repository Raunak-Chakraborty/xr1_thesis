#!/usr/bin/env python3
"""Read-only reproduction from the supplied parent CPU, FK and VAL476 archives."""
import argparse
import hashlib
import io
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from mibot.utils import joint_fk_contract as c
from mibot.utils.doosan_fk import measured_fk_metrics
from mibot.utils.joint_fk_provenance import build_calibration, transforms
from mibot.utils.joint_fk_replay import build_segment
from mibot.utils.joint_expanded_schedule import INVENTORY_FILE_SHA
from tools.evaluate_joint_fk_saved import HISTORICAL_CHECKPOINTS, OBSERVATION_SHA, read_historical, verify_model

p = c.parent
INDEPENDENT = "XR1_JOINT_INDEPENDENT_6464082_EVIDENCE.tar.gz"
INDEPENDENT_SHA = "7de58da8478ae8920d3e76b3c6f38524785cb500bbc16b0450713d762ba9984a"



def independently_reproduce(values, original, routes, inventory):
    permutation = torch.randperm(len(values), generator=torch.Generator("cpu").manual_seed(42)).numpy()
    limits = np.array([row["global_offset"] + row["num_frames"] for row in inventory])
    offsets = np.array([row["global_offset"] for row in inventory])

    def draw_rows(end):
        positions = permutation[288000:end]
        anchors = values[positions]
        episode = np.searchsorted(limits, anchors, side="right")
        return np.stack((positions, anchors, episode, anchors - offsets[episode], routes[positions],
                         anchors != original[positions]), axis=1).astype("<i8")

    def raw_sha(array):
        return hashlib.sha256(np.asarray(array, dtype="<i8").tobytes()).hexdigest()

    def hashes(rows):
        buffer = io.BytesIO()
        np.save(buffer, rows, allow_pickle=False)
        return dict(positions_sha256=raw_sha(rows[:, 0]), anchors_sha256=raw_sha(rows[:, 1]),
                    draw_array_sha256=raw_sha(rows), file_sha256=hashlib.sha256(buffer.getbuffer()).hexdigest())

    full = dict(positions_sha256=raw_sha(permutation), global_indices_sha256=raw_sha(values[permutation]))
    p.require(full == c.PERMUTATION, "Independent full permutation digest drift")
    extended, prior = draw_rows(768000), draw_rows(576000)
    p.require(hashes(extended) == c.SEGMENT and dict(draw_count=len(prior), **hashes(prior)) == c.PREVIOUS_SEGMENT
              and np.array_equal(prior, extended[:288000]), "Independent extended or original segment bytes differ")
    return extended

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("context", type=Path)
    args = parser.parse_args()
    evidence = args.context / "evidence"
    p.require(p.sha(evidence / INDEPENDENT) == INDEPENDENT_SHA, "Parent independent CPU archive drift")
    with tempfile.TemporaryDirectory() as work:
        scratch = Path(work)
        with tarfile.open(evidence / INDEPENDENT) as archive:
            checksums = {}
            for line in archive.extractfile("./SHA256SUMS").read().decode().splitlines():
                checksum, name = line.split(maxsplit=1)
                checksums[name.removeprefix("./")] = checksum

            def copy_verified(name):
                data = archive.extractfile("./preparation/" + name).read()
                dest = scratch / name
                dest.write_bytes(data)
                p.require(p.sha(dest) == checksums[f"preparation/{name}"], f"Parent archive member drift: {name}")
                return dest

            file = copy_verified("candidate_indices.npy")
            values = np.load(file, allow_pickle=False)
            routes_file = copy_verified("historical_route_ids.npy")
            proposals_file = copy_verified("schedule_proposal.json")
            p.require(p.sha(routes_file) == c.ROUTES_SHA and p.sha(proposals_file) == c.REPLACEMENTS_SHA,
                      "Unreviewed route or replacement records")
            routes = np.load(routes_file, allow_pickle=False)
            proposal = p.read(proposals_file)
            train_inventory = p.read(copy_verified("train_inventory.json"))
            p.require(len(proposal["proposals"]) == len({r["position"] for r in proposal["proposals"]}) == 97,
                      "Wrong replacement inventory")
            original = values.copy()
            for row in proposal["proposals"]:
                p.require(values[row["position"]] == row["after"], "Wrong replacement identity")
                original[row["position"]] = row["before"]
        original_buffer = io.BytesIO()
        np.save(original_buffer, original, allow_pickle=False)
        p.require(hashlib.sha256(original_buffer.getvalue()).hexdigest() == p.SCHEDULE_SHA, "Original schedule hash drift")
        inventory_path = p.KIT / "historical/train_episode_inventory.json"
        p.require(p.sha(inventory_path) == INVENTORY_FILE_SHA, "Original train draw episode inventory changed")
        inventory = p.read(inventory_path)
        p.require({r["episode"]: (r["frames"], r["sha256"]) for r in train_inventory} ==
                  {r["relative_episode"]: (r["num_frames"], r["sha256"]) for r in inventory},
                  "Independent train episodes differ from original schedule inventory")
        records = {row["relative_episode"]: row for row in inventory}
        independent = independently_reproduce(values, original, routes, inventory)
        actual = build_segment(scratch, values, original, routes, records, file)
        p.require(np.array_equal(independent, actual), "Production sampler differs from the independent archive reproduction")
        segment = p.read(scratch / "segment.json")
        print("PARENT_SAMPLER_SEGMENT", {k: segment[k] for k in c.SEGMENT})
        print("PREVIOUS_SEGMENT_EXACT_PREFIX", segment["previous_prefix"])
        for row in segment["per_2k"]:
            p.require(row["episodes"] == 255 and len(row["tasks"]) == 22, "Archived block coverage changed")
            print("PARENT_SEGMENT_BLOCK", row)
        chain, samples = build_calibration(evidence, scratch)
        for split in ("train", "val"):
            entries = [r for (part, _), r in samples.items() if part == split]
            q, xyz, angles = (np.concatenate([r[j] for r in entries]) for j in (2, 3, 4))
            proof = measured_fk_metrics(chain, q, transforms(xyz, angles), c.TOLERANCES)
            p.require(proof["passed"], "Sampled measured archive failed fixed FK thresholds")
            print("ARCHIVED_SAMPLED_FK", split, proof)
        from mibot.utils.joint_fk_loss import TorchChain
        actual = TorchChain(chain)(torch.from_numpy(q))
        torch.testing.assert_close(actual, torch.from_numpy(chain(q)), rtol=0, atol=1e-12)
        print("TORCH_NUMPY_ACTUAL_ARCHIVED_JOINTS=PASS", len(q))
    historical = read_historical(evidence / "XR1_JOINT_6464115_VAL476_20261213_190845.zip")
    selection = p.read(args.context / "baseline/selection476.json")["windows"]
    observed = None
    for label, checkpoint_sha in HISTORICAL_CHECKPOINTS.items():
        result, observed, _, audit = verify_model(lambda f: historical[f"predictions/{label}/{f}"], selection, observed)
        prefix = np.logical_and.accumulate(np.stack([r["common_mask"][:, :6].all(axis=1) for r in result]), axis=1)
        p.require(prefix[:, [2, 4, 7, 29]].sum(0).tolist() == [476, 476, 476, 451], "Archived common prefix drift")
        p.require(audit["new_checkpoint_sha256"] == checkpoint_sha
                  and audit["observation_identity"] == OBSERVATION_SHA, "Historical checkpoint or observations drift")
        print("ARCHIVED_VAL476_ONLY", label, audit["observation_identity"], len(result))


if __name__ == "__main__":
    main()
