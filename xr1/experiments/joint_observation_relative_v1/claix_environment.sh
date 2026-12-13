#!/usr/bin/env bash
# Sourced only inside a later reviewed CLAIX allocation from its source checkout.
: "${XR1_NEW_AUDIT_DIR:?Set a fresh isolated output directory}"
: "${XR1_NEW_RUN_ROOT:?Set a fresh isolated run directory}"
: "${XR1_REFERENCE_EVIDENCE:?Set the verified Job6271818 evidence archive}"
: "${XR1_FRAMEWORK_RECEIPT:?Set a fresh framework receipt path outside the audit directory}"
: "${XR1_APPROVED_SOURCE_MANIFEST_SHA256:?Set the approved implementation source manifest hash}"
: "${XR1_HF_OFFLINE_ENV:?Set the existing reviewed offline HuggingFace environment script}"
export XR1_PYTHON=/home/zk443626/robotics_thesis/envs/xr1_fp32/bin/python
export XR1_TRAIN_ROOT=/hpcwork/zk443626/robotics_thesis/transfer/xr1_claix_transfer_v1/dataset_v2/splits/train
export XR1_DOOSAN_ZIP_CACHE_ROOT=/hpcwork/zk443626/robotics_thesis/cache/frames_zip/v1
export PYTHONPATH="/home/zk443626/robotics_thesis/envs/xr1_motion_addons_v1:$PWD/xr1"
module load Python/3.11.5
source "$XR1_HF_OFFLINE_ENV"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MAX_LENGTH=12288
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
