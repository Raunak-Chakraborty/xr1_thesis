#!/usr/bin/env bash
XR1_SOURCE="$(realpath -e "$1")"
XR1_ENV=/home/zk443626/robotics_thesis/envs
XR1_PY="$XR1_ENV/xr1_fp32/bin/python"
module load Python/3.11.5
set -a
source /home/zk443626/robotics_thesis/configs/xr1_hf_offline.env
set +a
: "${HF_HOME:?Missing offline cache}"
export PYTHONPATH="$XR1_SOURCE/xr1:$XR1_ENV/xr1_motion_addons_v1"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export XR1_DOOSAN_ZIP_CACHE_ROOT=/hpcwork/zk443626/robotics_thesis/cache/frames_zip/v1
unset XR1_DOOSAN_OFFLINE_FRAME_ROOT HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE
export MAX_LENGTH=12288 CUBLAS_WORKSPACE_CONFIG=:4096:8
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$XR1_SOURCE"
