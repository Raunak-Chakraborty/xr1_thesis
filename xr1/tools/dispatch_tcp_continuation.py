#!/usr/bin/env python3
"""Review, submit or monitor the two independent H100 allocations."""
import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mibot.utils import tcp_continuation_contract as c
from mibot.utils.tcp_continuation_operations import stop_marker, validate_preparation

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
    marker = stop_marker(run)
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
    import shlex

    prepared = args.preparation.resolve(strict=True)
    common, recipes = validate_preparation(prepared, live=True, all_files=True)
    p.require(common["source_sha256"] == args.source_sha256 and p.sha(prepared / "common.json") == args.common_sha256,
              "Reviewed shared source/receipt SHA differs")
    for path, checksum in ((p.BASE, p.BASE_SHA), (c.PARENT_CHECKPOINT, p.MUON48_SHA)):
        p.require(p.sha(path) == checksum, f"CPU-reviewed model bytes changed: {path}")
    cpu_completed(common["job_id"])
    c.RUNS.mkdir(parents=True, exist_ok=True)
    logs = prepared.parent / "slurm"
    logs.mkdir(exist_ok=True)
    pending = []
    for (run_id, recipe), short, approved in zip(recipes.items(), ("generalist", "alignment"),
                                                 (args.generalist_sha256, args.alignment_sha256), strict=True):
        p.require(p.sha(prepared / run_id / "recipe.json") == approved, "Reviewed recipe SHA differs")
        run = c.RUNS.resolve() / run_id
        token = f"xr1_tcp_{short}_{args.common_sha256[:16]}"
        wrapper = c.KIT / f"train_{short}.sbatch"
        walltime = recipe["objective"]["walltime"]
        hours, minutes, seconds = map(int, walltime.split(":"))
        flags = ["--account=thes2452", "--partition=c23g", "--nodes=1", "--ntasks=1", "--gres=gpu:1",
                 "--cpus-per-task=12", "--mem=96G", f"--time={walltime}", "--signal=B:USR1@1200"]
        p.require(hours * 3600 + minutes * 60 + seconds == recipe["objective"]["cutoff"] + 1200
                  and all(f"#SBATCH {flag}" in wrapper.read_text().splitlines() for flag in flags),
                  "Walltime, cutoff, or Slurm wrapper changed")
        argv = ["sbatch", "--parsable", *flags, f"--job-name={token}",
                f"--output={logs / (run_id + '-%j.out')}", f"--error={logs / (run_id + '-%j.err')}",
                str(wrapper), str(p.SOURCE_ROOT), str(prepared), str(run), args.common_sha256]
        pending.append((logs / (run_id + ".jobid"), token, argv, run))
    with (logs / "matched-submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for ledger, token, argv, run in pending:
            if not ledger.exists() and not ledger.with_suffix(".json").exists():
                require_fresh(run)
                p.require(find_job(token) is None, f"Existing Slurm job claims {token}")
            if args.check_only:
                print(shlex.join(argv), flush=True)
        if not args.check_only:
            for spec in pending:
                print(f"{spec[3].name} {submit_one(*spec)}", flush=True)


def monitor(prepared):
    logs = prepared.resolve(strict=True).parent / "slurm"
    states = []
    for run_id, spec in c.VARIANTS.items():
        ledger = logs / f"{run_id}.jobid"
        if not ledger.is_file():
            print(json.dumps(dict(run_id=run_id, state="NO_JOB_ID")), flush=True)
            states.append(None)
            continue
        job = ledger.read_text().strip()
        p.require(job.isdecimal(), "Invalid job ID ledger")
        accounting = command("sacct", "-X", "-n", "-P", "-j", job, "-o",
                             "JobIDRaw,State,Start,End,Elapsed,Timelimit,ExitCode").splitlines()
        state = next((line.split("|")[1] for line in accounting if line.startswith(job + "|")), "")
        try:
            queue = command("squeue", "--start", "-h", "-j", job, "-o", "%T|%S|%e|%M").splitlines()
        except subprocess.CalledProcessError:
            if not state:
                raise
            queue = []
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
        errors = []
        err = logs / f"{run_id}-{job}.err"
        if err.is_file():
            errors = [line for line in err.read_text(errors="replace").splitlines()
                      if re.search(r"error|exception|killed|oom|fail", line, re.I)][-12:]
        print(json.dumps(dict(run_id=run_id, job_id=job, queue_start_end_elapsed=queue, accounting=accounting,
                              latest=latest, errors=errors,
                              failure=p.read(root / "failure.json") if (root / "failure.json").exists() else None,
                              saved=sorted(path.stem for path in (root / "checkpoints").glob("local-*.json")),
                              walltime=spec["walltime"], cutoff=spec["cutoff"])), flush=True)
        states.append(state)
    return all(state and state.split()[0].rstrip("+") in (
        "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "BOOT_FAIL")
               for state in states)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    launch = sub.add_parser("submit")
    watch = sub.add_parser("monitor")
    for cli in (launch, watch):
        cli.add_argument("--preparation", type=Path, required=True)
    launch.add_argument("--check-only", action="store_true")
    for key in ("source", "common", "generalist", "alignment"):
        launch.add_argument(f"--{key}-sha256", required=True)
    watch.add_argument("--interval", type=int, default=60)
    watch.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.command == "submit":
        submit(args)
    else:
        import time

        p.require(args.interval >= 1, "Monitor interval must be positive")
        while not monitor(args.preparation) and not args.once:
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
