#!/usr/bin/env bash
#SBATCH --job-name=xr1_joint_fk_shared_cpu
#SBATCH --account=thes2452
#SBATCH --partition=c23ms
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=04:00:00
set -Eeuo pipefail
umask 077
[[ $# == 3 && "$1" == /* && "$3" == /* ]]
export CUDA_VISIBLE_DEVICES=
unset WORLD_SIZE RANK LOCAL_RANK
source /home/zk443626/robotics_thesis/worktrees/xr1_joint_observation_relative_fk_from12k_v1/xr1/experiments/joint_observation_relative_fk_from12k_v1/claix_environment.sh
exec "$XR1_PY" -B "$WORKTREE/xr1/tools/prepare_joint_fk.py" qualify --output "$1" --source-sha256 "$2" --handoff "$3"
