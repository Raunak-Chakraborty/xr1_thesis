#!/usr/bin/env python3
"""Stage a checksum-bound selection of continuation checkpoints for VAL476."""
import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mibot.utils import joint_fk_contract as c

p = c.parent


def stage(prepared, output, source, requested):
    verified = c.validate_common(prepared / "common.json", source)
    output = output.resolve()
    p.require(output.parent == c.EXPORTS.resolve(strict=True), "Use a fresh dedicated evaluation export child")
    shared_files = set(verified[0]["files"]) | {"common.json", "common.json.sha256"}
    p.require(requested and all(run_id in c.VARIANTS and steps and len(set(steps)) == len(steps)
                               and all(type(step) is int and 0 < step <= c.STEPS for step in steps)
                               for run_id, steps in requested.items()), "Invalid requested candidate steps")
    final_receipts = {}
    for run_id, steps in requested.items():
        root = (c.RUNS / run_id).resolve()
        final_path = p.verify_sidecar(root / "final_receipt.json")
        final = p.read(final_path)
        p.require(final["status"] in ("COMPLETE", "GRACEFUL_STOP") and final["run_id"] == run_id
                  and final["cpu_receipt_sha256"] == p.sha(prepared / run_id / "cpu_receipt.json")
                  and all(final[key] == value for key, value in c.cursor(final["local_step"]).items()),
                  "Missing successful candidate-run final receipt")
        by_step = {r["local_step"]: r for r in final["candidate_records"]}
        p.require(set(steps) <= by_step.keys(), f"Requested checkpoint absent from {run_id} final receipt")
        final_receipts[run_id] = (final_path, by_step)
    all_entries = []
    output.mkdir(exist_ok=False)
    for name in sorted(shared_files):
        dest = output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(prepared / name, dest)
    for run_id in c.VARIANTS:
        variant_dir = output / run_id
        variant_dir.mkdir()
        for name in ("cpu_receipt.json", "cpu_receipt.json.sha256", "recipe.json"):
            shutil.copyfile(prepared / run_id / name, variant_dir / name)
        recipe, receipt = c.validate_receipt(prepared / run_id / "cpu_receipt.json", run_id, source,
                                             validated_common=verified)
        root = (c.RUNS / run_id).resolve()
        entries = requested.get(run_id, [])
        if not entries:
            continue
        final_path, by_step = final_receipts[run_id]
        shutil.copyfile(final_path, variant_dir / "final_receipt.json")
        shutil.copyfile(final_path.with_suffix(".json.sha256"), variant_dir / "final_receipt.json.sha256")
        for step in sorted(entries):
            record = by_step[step]
            checkpoint = p.verify_sidecar(root / record["file"])
            p.require(checkpoint == root / "checkpoints" / f"local-{step:06d}.ckpt"
                      and p.sha(checkpoint) == record["sha256"] and record["parent_step"] == c.PARENT_STEP + step
                      and record["recipe_sha256"] == p.digest(recipe) and record["run_id"] == run_id,
                      "Saved checkpoint hash or recipe differs")
            rel = f"{run_id}/checkpoints/{checkpoint.name}"
            dest = output / rel
            dest.parent.mkdir(exist_ok=True)
            try:
                os.link(checkpoint, dest)
            except OSError:
                with checkpoint.open("rb") as src, dest.open("xb") as target:
                    shutil.copyfileobj(src, target, 8 << 20)
            p.require(p.sha(dest) == record["sha256"], "Staged checkpoint hash differs")
            all_entries.append(dict(label=f"{run_id}-local-{step:06d}", file=rel, step=step, run_id=run_id,
                                    sha256=record["sha256"], receipt_sha256=p.sha(variant_dir / "cpu_receipt.json")))
    p.require(all_entries and len({r["sha256"] for r in all_entries}) == len(all_entries), "Invalid evaluation candidates")
    path = output / "candidates.json"
    p.exclusive_json(path, dict(schema="xr1-joint-fk-val476-candidates-v1", source_sha256=source,
                                common_sha256=p.sha(output / "common.json"), checkpoints=all_entries,
                                expected_val476_predictions=476 * len(all_entries)))
    p.write_sidecar(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, default=c.PREPARATION)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--all-numbered", action="store_true", help="stage all ten numbered checkpoints for both variants")
    parser.add_argument("checkpoint", nargs="*", help="run-id:local-step")
    args = parser.parse_args()
    p.require(args.all_numbered != bool(args.checkpoint), "Choose --all-numbered or explicit run-id:local-step values")
    requested = {run_id: list(c.CHECKPOINT_STEPS) for run_id in c.VARIANTS} if args.all_numbered else {}
    seen = set()
    for item in args.checkpoint:
        run_id, update = item.split(":")
        step = int(update)
        p.require(run_id in c.VARIANTS and 0 < step <= c.STEPS and (run_id, step) not in seen,
                  "Wrong or duplicate candidate")
        seen.add((run_id, step))
        requested.setdefault(run_id, []).append(step)
    stage(args.preparation, args.output, args.source_sha256, requested)


if __name__ == "__main__":
    main()
