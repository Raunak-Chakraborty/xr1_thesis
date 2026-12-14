#!/usr/bin/env bash
#SBATCH --job-name=xr1_tcp_expanded_cpu
#SBATCH --account=thes2452
#SBATCH --partition=c23ms
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
set -Eeuo pipefail
umask 077
export CUDA_VISIBLE_DEVICES=
unset WORLD_SIZE RANK LOCAL_RANK
WORKTREE=/home/zk443626/robotics_thesis/worktrees/xr1_tcp_expanded_trajectory_48k_v1
ENVROOT=/home/zk443626/robotics_thesis/envs
PY="$ENVROOT/xr1_fp32/bin/python"
: "${1:?Supply a new absolute preparation directory}" "${2:?Supply audited offline HF_HOME}"
module load Python/3.11.5
export HF_HOME="$2"
export PYTHONPATH="$WORKTREE/xr1:$ENVROOT/xr1_motion_addons_v1"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export XR1_DOOSAN_ZIP_CACHE_ROOT=/hpcwork/zk443626/robotics_thesis/cache/frames_zip/v1
unset XR1_DOOSAN_OFFLINE_FRAME_ROOT
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE
export MAX_LENGTH=12288 CUBLAS_WORKSPACE_CONFIG=:4096:8
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$WORKTREE"
args=()
if [[ $# == 3 ]]; then args=(--historical-log "$3"); fi
[[ $# == 2 || $# == 3 ]]
exec "$PY" -B xr1/tools/prepare_tcp_expanded.py audit --output "$1" --hf-home "$HF_HOME" "${args[@]}"
