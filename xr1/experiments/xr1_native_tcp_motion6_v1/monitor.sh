#!/usr/bin/env bash
set -Eeuo pipefail
job="$1"
log="$2"
squeue --start -j "$job" -o '%.12i %.12T %.19S %.19e %.12M %R'
sacct -X -j "$job" --format=JobID,State,Start,End,Elapsed,Timelimit,ExitCode
if [[ -r "$log" ]]; then tail -n 12 "$log"; fi
