#!/usr/bin/env bash
# Source with the isolated reviewed native checkout as the first argument.
module load Python/3.11.5
XR1_BASE=/home/zk443626/robotics_thesis
export XR1_PY="$XR1_BASE/envs/xr1_fp32/bin/python"
source "$XR1_BASE/configs/xr1_hf_offline.env"
export PYTHONPATH="$XR1_BASE/envs/xr1_motion_addons_v1:$1/xr1"
export XR1_DOOSAN_ZIP_CACHE_ROOT=/hpcwork/zk443626/robotics_thesis/cache/frames_zip/v1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MAX_LENGTH=12288
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 USE_TF=0
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
