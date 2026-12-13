#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
[[ $# == 5 && "$1" == /* && "$2" == /* ]]
RECEIPT="$1"
RUN_ID="$4"
KIT=/home/zk443626/robotics_thesis/worktrees/xr1_joint_observation_relative_fk_from12k_v1/xr1/experiments/joint_observation_relative_fk_from12k_v1
source "$KIT/joint_fk_stop.sh"
arm_stop_marker "$2" /hpcwork/zk443626/robotics_thesis/runs/joint_observation_relative_fk_from12k_v1 "$RUN_ID"
export XR1_JOINT_WALLTIME="$5"
case "$RUN_ID:$5" in
    joint-control-001:11:30:00) export XR1_JOINT_CUTOFF=40200 ;;
    joint-fk-001:13:00:00) export XR1_JOINT_CUTOFF=45600 ;;
    *) exit 2 ;;
esac
allocation="$(squeue -h -j "$SLURM_JOB_ID" -o '%S|%l')"
IFS='|' read -r allocation_start allocation_limit <<< "$allocation"
[[ "$allocation_limit" == "$XR1_JOINT_WALLTIME" || "$allocation_limit" == "${XR1_JOINT_WALLTIME#0}" ]]
export XR1_JOINT_ALLOCATION_START
XR1_JOINT_ALLOCATION_START="$(date -d "$allocation_start" +%s)"
[[ "$XR1_JOINT_ALLOCATION_START" =~ ^[0-9]+$ ]]
source "$KIT/claix_environment.sh"
"$XR1_PY" -B -m torch.distributed.run --standalone --nproc_per_node=1 \
    "$WORKTREE/xr1/tools/train_joint_fk.py" --receipt "$RECEIPT" --run-root "$RUN" --source-sha256 "$3" &
wait_for_training "$!"
(cd "$RUN" && sha256sum -c final_receipt.json.sha256)
