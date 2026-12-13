#!/usr/bin/env bash
#SBATCH --job-name=xr1_joint_expanded
#SBATCH --account=thes2452
#SBATCH --partition=c23g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=23:55:00
#SBATCH --signal=B:USR1@1200
set -Eeuo pipefail
umask 077
[[ $# == 2 && "$1" == /* && "$2" == /* ]]
RECEIPT="$1"
RUN="$2"
WORKTREE=/home/zk443626/robotics_thesis/worktrees/xr1_joint_observation_relative_muon_expanded_v2
RUN_PARENT=/hpcwork/zk443626/robotics_thesis/runs/joint_observation_relative_muon_expanded_v2
[[ "$(dirname "$RUN")" == "$RUN_PARENT" && -d "$RUN_PARENT" && ! -e "$RUN" ]]
export XR1_JOINT_ALLOCATION_START
XR1_JOINT_ALLOCATION_START="${SLURM_JOB_START_TIME:-$(date +%s)}"
export XR1_JOINT_SIGNAL_PATH="$RUN.STOP_REQUESTED"
[[ ! -e "$XR1_JOINT_SIGNAL_PATH" ]]
trap 'wait_interrupted=1; if [[ ! -e "$XR1_JOINT_SIGNAL_PATH" ]]; then (set -o noclobber; : > "$XR1_JOINT_SIGNAL_PATH"); fi; printf "SLURM_USR1=RECEIVED\n"' USR1

source "$WORKTREE/xr1/experiments/joint_observation_relative_muon_expanded_v2/claix_environment.sh"
"$XR1_PY" -B -m torch.distributed.run --standalone --nproc_per_node=1 \
    "$WORKTREE/xr1/tools/train_joint_expanded.py" --receipt "$RECEIPT" --run-root "$RUN" &
child=$!
while :; do
    wait_interrupted=0
    set +e
    wait "$child"
    status=$?
    set -e
    if (( wait_interrupted && status > 128 )); then continue; fi
    break
done
if (( status != 0 )); then exit "$status"; fi
test -s "$RUN/final_receipt.json"
(cd "$RUN" && sha256sum -c final_receipt.json.sha256)
