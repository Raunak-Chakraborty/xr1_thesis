#!/usr/bin/env python3
"""Verify the immutable input archive identities without loading a model or contacting CLAIX."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mibot.utils import tcp_continuation_contract as c

p = c.parent


def zip_inventory(path):
    p.verify_sidecar(path)
    with zipfile.ZipFile(path) as archive:
        p.require(archive.testzip() is None, f"Corrupt archive: {path}")
        return archive.namelist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--seed", type=Path, required=True)
    args = parser.parse_args()
    context, seed = args.context.resolve(), args.seed.resolve()
    evidence = context / "evidence"
    latest = evidence / "latest"
    snapshot = p.read(latest / "input/tcp/cpu_receipt.json")
    files = p.manifest(seed / "SOURCE.seed.sha256")
    p.require(files == snapshot["source_files"] and len(files) == 134 and p.digest(files) == c.SEED_SOURCE,
              "Exact expanded TCP training source mismatch")
    p.verify_files(seed, files)
    p.require((seed / "SOURCE.seed.sha256").read_bytes() == (p.SOURCE_ROOT / "SOURCE.seed.sha256").read_bytes(),
              "Original raw-file seed manifest changed")
    print(f"expanded seed: 134 files, receipt digest {p.digest(files)}, raw inventory file SHA {p.sha(seed / 'SOURCE.seed.sha256')}")
    recipe = p.read(latest / "input/tcp/recipe.json")
    final = p.read(latest / "input/tcp/final_receipt.json")
    p.require(p.digest(recipe) == snapshot["recipe_sha256"] == final["recipe_sha256"]
              and final["finished_target"] and final["global_step"] == c.parent.STEPS
              and p.read(latest / "status.json")["total_verified_predictions"] == 10_472,
              "Latest expanded training/evaluation receipts differ")
    joint = context / "reference_joint"
    jf = p.manifest(joint / "SOURCE.child.sha256")
    p.require(len(jf) == 200 and p.sha(joint / "SOURCE.child.sha256") == "09b765b4ff5878d664767a961b4daab1e12227f912d90c9b839295cb373f1a01",
              "Final successful joint source inventory mismatch")
    p.verify_files(joint, jf)
    joint_cpu = evidence / "XR1_JOINT_FK_CPU_AFTER_6529288.zip"
    zip_inventory(joint_cpu)
    with zipfile.ZipFile(joint_cpu) as bundle:
        row = json.loads(bundle.read("preparation/common.json"))
        cpu = json.loads(bundle.read("preparation/production_cpu.json"))
        p.require(row["slurm_job_id"] == 6529451 and row["source_sha256"] == p.sha(joint / "SOURCE.child.sha256")
                  and cpu["batch"] == 1 and cpu["packed_batch"] == 24 and not cpu["gpu_full_batch24_qualified"],
                  "Wrong joint CPU recovery evidence")
        for line in bundle.read("SHA256SUMS").decode().splitlines():
            checksum, member = line.split()
            p.require(hashlib.sha256(bundle.read(Path(member).as_posix())).hexdigest() == checksum, f"Joint CPU ZIP mismatch: {member}")
        print(f"joint CPU job {row['slurm_job_id']}: full B1, packed B24, peak {cpu['peak_rss_kib']} KiB")
    for archive in sorted((latest / "input/joint").glob("*.zip")):
        files = zip_inventory(archive)
        with zipfile.ZipFile(archive) as bundle:
            print(f"{archive.name}: {len(files)} verified archive entries")
            for name in files:
                if ("final_receipt" in name or "startup" in name) and name.endswith(".json"):
                    obj = json.loads(bundle.read(name))
                    print(name, {k: v for k, v in obj.items() if isinstance(v, (int, float, str))})
    baseline = context / "baseline"
    p.require(p.sha(baseline / "selection476.json") == c.SELECTION_SHA, "VAL476 seed mismatch")
    p.require(len(p.read(baseline / "muon48_metrics.json")) == 476, "Missing saved baseline metrics")
    with (latest / "tcp/comparison.csv").open() as stream:
        compared = {r["model"]: r for r in csv.DictReader(stream)}
    p.require("muon48" in compared and len(list((latest / "tcp").glob("gpu-*/*/*_trajectory_windows.csv"))) == 12,
              "Latest TCP comparison/windows provenance differs")
    for path in (latest / "tcp").glob("gpu-*/*/*_trajectory_windows.csv"):
        with path.open() as stream:
            counts = collections.Counter(row["scope"] for row in csv.DictReader(stream))
        p.require(counts == {"legacy_full": 476, "held_target_prefix": 476}, f"Incorrect trajectory rows {path}")
        p.require(path.with_name(path.name.replace("_windows.csv", "_summary.json")).is_file(), "Missing TCP summary")
    paired = p.read(latest / "joint/results/final/paired_measured_cartesian.json")
    p.require(paired["selection_sha256"] == c.SELECTION_SHA and not paired["sealed_test_opened"], "Wrong paired joint results")
    first = next(iter(paired["comparisons"].values()))["Muon48"]
    print("Saved paired baseline",
          first["8"]["vertical_square_peg"]["xy_mm"]["second"],
          first["8"]["near_hole_release_tcp_proxy"]["xyz_mm"]["second"])
    metadata = p.read(c.KIT / "val476_common_prefix.json")
    archived_rows = latest / "joint/results/final/paired_measured_cartesian-windows.jsonl"
    p.require(p.sha(archived_rows) == metadata["source_sha256"], "Saved common prefix extraction source changed")
    with archived_rows.open() as stream:
        for index in metadata["windows"]:
            recorded = json.loads(next(stream))
            w = recorded["window"]
            p.require(index == dict(episode=w["episode_relative"], frame=w["frame_index"], seed=w["seed"],
                                    valid=recorded["common_valid_rows"], near=recorded["near_hole_release_tcp_proxy"]),
                      "Common prefix row drift")
    fixes = p.read(latest / "launcher/sourcefix.json")
    for name, key in (("launch.py", "original_launch_sha256"), ("sourcefix.py", "repair_sha256")):
        p.require(p.sha(latest / "launcher" / name) == fixes[key], f"Archived launcher bytes differ: {name}")
    p.require(p.sha(joint / "xr1/tools/evaluate_joint_fk.py") == fixes["entry_sha256"]
              and p.sha(joint / "xr1/experiments/joint_observation_relative_muon_expanded_v2/evaluate_joint_expanded.py")
              == fixes["reference_sha256"], "Joint sourcefix evaluator bindings differ")
    overlay = p.sha(latest / "launcher/tcp_foreground.py")
    p.require(overlay == p.read(latest / "campaign.json")["overlay"]
              == p.read(latest / "tcp/foreground_campaign.json")["overlay_sha256"], "TCP foreground binding differs")
    print("Verified archived evaluations: 10,472 predictions. New predictions executed: 0.")


if __name__ == "__main__":
    main()
