#!/usr/bin/env bash
#SBATCH --job-name=xr1_native6_train
#SBATCH --account=thes2452
#SBATCH --partition=c23g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=23:55:00
#SBATCH --signal=B:USR1@900
#SBATCH --no-requeue
set -Eeuo pipefail
umask 077
W="$1"
PREP="$2"
RUN="$3"
APPROVED="$4"
test "$#" -eq 4
K="$W/xr1/experiments/xr1_native_tcp_motion6_v1"
test "$(dirname "$RUN")" = /hpcwork/zk443626/robotics_thesis/runs/xr1_native_tcp_motion6_v1
mkdir "$RUN"
trap 'status=$?; if (( status != 0 )); then printf "job=%s exit=%s\n" "$SLURM_JOB_ID" "$status" > "$RUN/launcher_failure.txt"; fi' EXIT
stop_signal=0
trap 'stop_signal=1; touch "$RUN/STOP_REQUESTED"; echo NATIVE_SLURM_STOP_REQUESTED' USR1
source "$K/claix_environment.sh" "$W"
cd "$W"
"$XR1_PY" -B "$K/contract.py" verify
export XR1_SLURM_END_EPOCH="${SLURM_JOB_END_TIME:-}"
if [[ ! "$XR1_SLURM_END_EPOCH" =~ ^[0-9]+$ ]]; then
    end="$(squeue -h -j "$SLURM_JOB_ID" -o %e)"
    XR1_SLURM_END_EPOCH="$(date -d "$end" +%s)"
fi
"$XR1_PY" -u -B "$K/train.py" "$PREP" "$RUN" "$APPROVED" > "$RUN/training.log" 2>&1 &
child=$!
while :; do
    stop_signal=0
    set +e
    wait "$child"
    status=$?
    set -e
    if (( ! stop_signal || status <= 128 )); then break; fi
done
tail -n 25 "$RUN/training.log"
exit "$status"
