#!/usr/bin/env python3
"""Review, submit or monitor the two independent H100 allocations."""
import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mibot.utils import joint_fk_contract as c
from tools.prepare_joint_fk import verify_live_parent

p = c.parent
DEFINITIVE_REJECTION = re.compile(
    r"Batch job submission failed: (Invalid account|Invalid partition|Invalid time limit|"
    r"Requested node configuration is not available|Job violates accounting/QOS policy)", re.I)


def command(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.PIPE).strip()


def cpu_completed(job, cli=command):
    lines = cli("sacct", "-X", "-j", str(job), "-n", "-P", "-o", "JobIDRaw,State,ExitCode").splitlines()
    rows = [line.split("|")[1:3] for line in lines if line.split("|")[0] == str(job)]
    p.require(rows == [["COMPLETED", "0:0"]], "Independent CPU Slurm allocation is not COMPLETED/0:0")


def require_fresh(run):
    marker = c.stop_marker(run)
    p.require(not (run.exists() or run.is_symlink() or marker.exists() or marker.is_symlink()),
              f"Run root already exists or a stale stop marker is present: {run}")


def find_job(token, cli=command):
    active = cli("squeue", "-h", "--name", token, "-o", "%i|%j").splitlines()
    # Search all records since the reviewed experiment handoff, including a job
    # already removed from the live queue before its local ID was published.
    history = cli("sacct", "-X", "-n", "-P", "-S", "2026-12-13", "--name", token,
                  "-o", "JobIDRaw,JobName%64").splitlines()
    hits = {job for line in active + history for job, name, *_ in [line.split("|")]
            if name.strip() == token and job.isdecimal()}
    p.require(len(hits) <= 1, f"Multiple Slurm jobs already use submission token {token}")
    return next(iter(hits), None)


def publish_text(path, value, *, replace=False):
    with NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}-", delete=False) as file:
        tmp = Path(file.name)
        file.write(value)
        file.flush()
        os.fsync(file.fileno())
    try:
        if replace:
            tmp.replace(path)
        else:
            os.link(tmp, path)
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def replace_journal(path, row):
    publish_text(path, json.dumps(row, sort_keys=True) + "\n", replace=True)


def submit_one(ledger, token, argv, run, cli=command):
    journal = ledger.with_suffix(".json")
    if ledger.exists():
        job = ledger.read_text().strip()
        p.require(job.isdecimal() and p.read(journal)["token"] == token, "Existing submission ledger identity drift")
        return job
    state = p.read(journal) if journal.exists() else None
    if state is not None:
        p.require(state["token"] == token and state["argv"] == argv, "Submission intent changed")
    job = find_job(token, cli)
    if job is None:
        p.require(state is None or state["status"] == "REJECTED",
                  "Unresolved sbatch outcome. Recover by checking the exact Slurm job name before any retry.")
        require_fresh(run)
        replace_journal(journal, dict(token=token, argv=argv, status="PREPARED"))
        try:
            response = cli(*argv)
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or "").strip()
            if DEFINITIVE_REJECTION.search(detail):
                replace_journal(journal, dict(token=token, argv=argv, status="REJECTED", detail=detail))
            raise RuntimeError(f"Slurm submission failed for {token}: {detail}") from exc
        job = response.split(";", 1)[0].strip()
        p.require(job.isdecimal() and int(job) > 0, "Ambiguous sbatch response. Inspect Slurm by exact job name.")
    else:
        p.require(state is not None, f"Standalone Slurm job already claims token {token}; inspect it before proceeding")
    # Write the job ID first. A crash before publication is recovered from Slurm
    # using the PREPARED token. A rerun after publication reuses this exact ID.
    publish_text(ledger, job + "\n")
    return job


def submit(args):
    p.require(c.ROOT == c.STAGED.resolve(), "Use the staged candidate source on CLAIX")
    prepared = args.preparation.resolve(strict=True)
    p.require(prepared == c.PREPARATION.resolve(), "Use the dedicated shared preparation")
    common_path = prepared / "common.json"
    p.require(p.sha(common_path) == args.common_sha256, "Common qualification hash differs from review")
    verified = c.validate_common(common_path, args.source_sha256)
    cpu_completed(verified[0]["slurm_job_id"])
    parent_receipt = verify_live_parent()
    p.require(p.sha(c.PARENT_RECEIPT) == p.read(prepared / "parent_verification.json")["receipt_sha256"]
              and parent_receipt["source_sha256"] == c.PARENT_SOURCE, "Parent binding changed")
    logs = prepared.parent / "slurm"
    logs.mkdir(exist_ok=True)
    c.RUNS.mkdir(parents=True, exist_ok=True)
    run_parent = c.RUNS.resolve(strict=True)
    pending = []
    for run_id, short, approved in zip(c.VARIANTS, ("control", "fk"), (args.control_sha256, args.fk_sha256), strict=True):
        path = prepared / run_id / "cpu_receipt.json"
        recipe, receipt = c.validate_receipt(path, run_id, args.source_sha256, validated_common=verified)
        p.require(receipt["recipe_sha256"] == approved, "Actual recipe hash differs from approved variant")
        run = run_parent / run_id
        token = f"xr1_{short}_{args.common_sha256[:16]}"
        wrapper = c.KIT / f"train_joint_{short}.sbatch"
        flags = [f"--{name.replace('_', '-')}={value}" for name, value in recipe["resources"].items()]
        flags.extend([f"--time={recipe['walltime']}", f"--signal=B:USR1@{recipe['reserve_seconds']}"])
        p.require(all(f"#SBATCH {flag}" in wrapper.read_text().splitlines() for flag in flags)
                  and recipe["cutoff_seconds"] + recipe["reserve_seconds"]
                  == c.duration_seconds(recipe["walltime"]) == recipe["allocation_seconds"],
                  "Wrapper resources or cutoff differ from recipe")
        argv = ["sbatch", "--parsable", *flags, f"--job-name={token}",
                f"--output={logs / (run_id+'-%j.out')}", f"--error={logs / (run_id+'-%j.err')}",
                str(wrapper), str(path), str(run), args.source_sha256]
        pending.append((logs / (run_id + ".jobid"), token, argv, run))
    p.require(len({spec[3] for spec in pending}) == 2, "Run paths overlap")
    with (logs / "matched-submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for ledger, token, argv, run in pending:
            if not ledger.exists() and not ledger.with_suffix(".json").exists():
                require_fresh(run)
                p.require(find_job(token) is None, f"Existing Slurm job claims {token}")
        if args.check_only:
            for _, _, argv, _ in pending:
                import shlex
                print(shlex.join(argv))
            return
        for spec in pending:
            print(f"{spec[3].name} {submit_one(*spec)}", flush=True)


def queue_forecast(lines, run_id):
    result = []
    for line in lines:
        state, start, end, elapsed = line.split("|")
        time_limit = c.VARIANTS[run_id][1]
        if end in ("", "N/A", "Unknown") and start not in ("", "N/A", "Unknown"):
            try:
                end = (datetime.fromisoformat(start) + timedelta(seconds=c.duration_seconds(time_limit))).isoformat()
            except ValueError:
                pass
        result.append(dict(state=state, expected_start=start, expected_end=end, elapsed=elapsed))
    return result


def monitor(prepared):
    logs = prepared.resolve(strict=True).parent / "slurm"
    for run_id in c.VARIANTS:
        ledger = logs / f"{run_id}.jobid"
        if not ledger.is_file():
            print(json.dumps(dict(run_id=run_id, state="NO_JOB_ID")))
            continue
        job = ledger.read_text().strip()
        p.require(job.isdecimal(), "Invalid job ID ledger")
        accounting = command("sacct", "-X", "-n", "-P", "-j", job, "-o",
                             "JobIDRaw,State,Start,End,Elapsed,Timelimit,ExitCode").splitlines()
        try:
            scheduling = command("squeue", "--start", "-h", "-j", job, "-o", "%T|%S|%e|%M").splitlines()
        except subprocess.CalledProcessError:
            if not any(row.startswith(f"{job}|") for row in accounting):
                raise
            scheduling = []
        root = c.RUNS / run_id
        metrics = root / "progress.jsonl"
        latest = None
        if metrics.is_file():
            for line in reversed(metrics.read_text().splitlines()):
                try:
                    latest = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue
        saved = [p.read(file) for file in sorted((root / "checkpoints").glob("local-*.json"))]
        print(json.dumps(dict(run_id=run_id, job_id=job, queue=queue_forecast(scheduling, run_id),
                              accounting=accounting, latest=latest, checkpoints=saved,
                              target=c.cursor(c.STEPS), walltime=c.VARIANTS[run_id][1],
                              cutoff_seconds=c.VARIANTS[run_id][2]), sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    launch = sub.add_parser("submit")
    watch = sub.add_parser("monitor")
    for cli in (launch, watch):
        cli.add_argument("--preparation", type=Path, default=c.PREPARATION)
    launch.add_argument("--check-only", action="store_true")
    for key in ("source", "common", "control", "fk"):
        launch.add_argument(f"--{key}-sha256", required=True)
    args = parser.parse_args()
    if args.command == "submit":
        submit(args)
    else:
        monitor(args.preparation)


if __name__ == "__main__":
    main()
