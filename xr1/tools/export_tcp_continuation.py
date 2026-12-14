#!/usr/bin/env python3
"""CPU-only validated numbered checkpoint export and once-only transfer manifest."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mibot.utils import tcp_continuation_contract as c
from mibot.utils.tcp_continuation_operations import copy_verified, evidence_zip, validate_preparation

p = c.parent


def entries_from(root, recipe, every):
    for step in range(every, c.STEPS + 1, every):
        label = f"local-{step:06d}"
        path = root / "checkpoints" / f"{label}.json"
        if not path.exists():
            continue
        row = p.read(p.verify_sidecar(path))
        p.require(row["step"] == step and row["file"] == f"{label}.ckpt" and row["run_id"] == root.name
                  and row["recipe_sha256"] == p.digest(recipe) and row["graceful"] is False
                  and step >= c.FINALIZE, "Wrong numbered checkpoint export metadata")
        yield row


def export(prepared, destination, every):
    p.require(os.getenv("CUDA_VISIBLE_DEVICES") == "", "Checkpoint export requires hidden CUDA")
    import torch
    from mibot.utils.tcp_continuation_checkpoint import validate_checkpoint
    from tools.dispatch_tcp_continuation import command

    common, recipes = validate_preparation(prepared, all_files=True)
    policy = p.read(prepared / "policy.json")
    destination.mkdir(parents=True, exist_ok=True)
    lock = destination / ".export.lock"
    with lock.open("a") as stream:
        import fcntl

        fcntl.flock(stream, fcntl.LOCK_EX)
        entries, outcomes = [], {}
        logs = prepared.parent / "slurm"
        for run_id, recipe in recipes.items():
            root = c.RUNS.resolve() / run_id
            ledger = logs / f"{run_id}.jobid"
            if not ledger.is_file():
                outcomes[run_id] = dict(state="NO_JOB")
                continue
            job = ledger.read_text().strip()
            p.require(job.isdecimal(), "Invalid Slurm job identity")
            accounting = command("sacct", "-X", "-j", job, "-n", "-P", "-o",
                                 "JobIDRaw,State,ExitCode,Start,End,Elapsed").splitlines()
            terminal = [row for row in accounting if row.startswith(job + "|")]
            p.require(len(terminal) == 1 and terminal[0].split("|")[1].split()[0].rstrip("+") in (
                "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "BOOT_FAIL"),
                "Export requires terminal accounting for submitted variants")
            final_path = root / "final_receipt.json"
            final = None
            if final_path.exists():
                final = p.read(p.verify_sidecar(final_path))
                p.require(final["file"] == f"local-{final['step']:06d}-graceful.ckpt"
                          and final["slurm_job_id"] == int(job) and final["run_id"] == run_id
                          and final["recipe_sha256"] == p.digest(recipe), "Invalid terminal receipt")
                final_ckpt = root / "checkpoints" / final["file"]
                p.require(p.sha(final_ckpt) == final["sha256"], "Terminal checkpoint checksum drift")
                saved = torch.load(final_ckpt, map_location="cpu", mmap=True, weights_only=False)
                p.require(validate_checkpoint(saved, recipe, policy) == final["step"]
                          and final["calibration"] == saved["calibration"], "Terminal checkpoint metadata drift")
                del saved
            outcomes[run_id] = dict(accounting=terminal[0], final=final)
            evidence = {}
            for file in (root / "training-evidence.zip", root / "training-evidence.zip.sha256",
                         logs / f"{run_id}-{job}.out", logs / f"{run_id}-{job}.err",
                         ledger, ledger.with_suffix(".json"), root / "failure.json"):
                if file.is_file():
                    evidence[file.name] = file
            if evidence:
                evidence_zip(destination / f"{run_id}-outcome.zip", evidence)
            for row in entries_from(root, recipe, every):
                path = root / "checkpoints" / row["file"]
                p.require(p.sha(path) == row["sha256"], f"Numbered checkpoint changed: {path}")
                saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
                p.require(validate_checkpoint(saved, recipe, policy) == row["step"]
                          and row["calibration"] == saved["calibration"], "Numbered checkpoint metadata drift")
                del saved
                relative = f"checkpoints/{run_id}/{path.name}"
                copy_verified(path, destination / relative, row["sha256"], link=True)
                entries.append(row | dict(file=relative, label=f"{run_id}-{row['label']}"))
        names = ["common.json", "common.json.sha256", "effective_config.json", "coverage.json", "policy.json",
                 "parent_masters.json", "cpu_gate.json"]
        names += [f"{run_id}/{name}" for run_id in c.VARIANTS for name in
                  ("recipe.json", "cpu_receipt.json", "cpu_receipt.json.sha256")]
        for name in names:
            copy_verified(prepared / name, destination / name, p.sha(prepared / name))
        checksum_list = destination / "CHECKPOINTS.sha256"
        checksums = "".join(f"{row['sha256']}  {row['file']}\n" for row in entries)
        index = destination / "candidates.json"
        payload = dict(schema=c.SCHEMA, every=every, source_sha256=common["source_sha256"], outcomes=outcomes,
                       checkpoints=entries, expected_full_every2k=16,
                       missing_numbered=[f"{run_id}-local-{step:06d}" for run_id in c.VARIANTS
                                         for step in range(every, c.STEPS + 1, every)
                                         if not any(row["run_id"] == run_id and row["step"] == step for row in entries)])
        if index.exists():
            p.require(p.read(p.verify_sidecar(index)) == payload and checksum_list.read_text() == checksums,
                      "Existing export differs; preserve it and use a new destination")
        else:
            if checksum_list.exists():
                p.require(checksum_list.read_text() == checksums, "Conflicting checkpoint inventory")
            else:
                checksum_list.write_text(checksums)
            p.exclusive_json(index, payload)
            p.write_sidecar(index)
        with tempfile.TemporaryDirectory(dir=destination) as tmp:
            result = Path(tmp) / "outcomes.json"
            result.write_text(json.dumps(outcomes, sort_keys=True))
            cpu_files = {f"preparation/{name}": prepared / name for name in common["prepared_files"]}
            for name in names:
                cpu_files[f"preparation/{name}"] = prepared / name
            for suffix in ("out", "err"):
                slurm_cpu = logs / f"cpu-{common['job_id']}.{suffix}"
                if slurm_cpu.is_file():
                    cpu_files[f"slurm/{slurm_cpu.name}"] = slurm_cpu
            evidence_zip(destination / "training-combined-evidence.zip", {
                **cpu_files,
                **{file.name: file for file in destination.glob("*-outcome.zip*")},
                **{f.name: f for f in (index, index.with_suffix(".json.sha256"), checksum_list, result)},
            })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--every", type=int, choices=(2000, 4000), default=2000)
    args = parser.parse_args()
    export(args.preparation.resolve(strict=True), args.output.resolve(), args.every)
