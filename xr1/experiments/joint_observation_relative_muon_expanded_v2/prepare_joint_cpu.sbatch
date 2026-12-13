#!/usr/bin/env bash
#SBATCH --job-name=xr1_joint_expanded_cpu
#SBATCH --account=thes2452
#SBATCH --partition=c23ms
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
set -Eeuo pipefail
umask 077
[[ $# == 6 && "$1" == /* && "$3" == /* && "$5" == /* ]]
export CUDA_VISIBLE_DEVICES=
unset WORLD_SIZE RANK LOCAL_RANK
source /home/zk443626/robotics_thesis/worktrees/xr1_joint_observation_relative_muon_expanded_v2/xr1/experiments/joint_observation_relative_muon_expanded_v2/claix_environment.sh
exec "$XR1_PY" -B "$WORKTREE/xr1/tools/prepare_joint_expanded.py" audit     --output "$1" --source-sha256 "$2" --converter "$3" --converter-sha256 "$4" --policy "$5" --policy-sha256 "$6"
