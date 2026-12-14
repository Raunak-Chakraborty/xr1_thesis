#!/usr/bin/env bash
#SBATCH --job-name=xr1_tcp_expanded
#SBATCH --account=thes2452
#SBATCH --partition=c23g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=23:45:00
#SBATCH --signal=B:USR1@1800
set -Eeuo pipefail
umask 077
[[ $# == 2 ]]
RECEIPT="$1"
RUN="$2"
WORKTREE=/home/zk443626/robotics_thesis/worktrees/xr1_tcp_expanded_trajectory_48k_v1
RUN_PARENT=/hpcwork/zk443626/robotics_thesis/runs/tcp_muon_expanded_trajectory_48k_v1
ENVROOT=/home/zk443626/robotics_thesis/envs
PY="$ENVROOT/xr1_fp32/bin/python"
[[ "$(dirname "$RUN")" == "$RUN_PARENT" && -d "$RUN_PARENT" && ! -e "$RUN" ]]
export XR1_TCP_ALLOCATION_START
XR1_TCP_ALLOCATION_START="${SLURM_JOB_START_TIME:-$(date +%s)}"
export XR1_TCP_SIGNAL_PATH="$RUN.STOP_REQUESTED"
[[ ! -e "$XR1_TCP_SIGNAL_PATH" ]]
trap 'if [[ ! -e "$XR1_TCP_SIGNAL_PATH" ]]; then (set -o noclobber; : > "$XR1_TCP_SIGNAL_PATH"); fi; printf "SLURM_USR1=RECEIVED\n"' USR1

module load Python/3.11.5
export PYTHONPATH="$WORKTREE/xr1:$ENVROOT/xr1_motion_addons_v1"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export XR1_DOOSAN_ZIP_CACHE_ROOT=/hpcwork/zk443626/robotics_thesis/cache/frames_zip/v1
unset XR1_DOOSAN_OFFLINE_FRAME_ROOT
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE
export MAX_LENGTH=12288 CUBLAS_WORKSPACE_CONFIG=:4096:8
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$WORKTREE"
HF_HOME="$("$PY" -B - "$RECEIPT" <<'PY'
import os
import sys
from pathlib import Path
from mibot.utils.tcp_expanded_contract import read, verify_sidecar
receipt = read(verify_sidecar(Path(sys.argv[1])))
home = Path(receipt['hf_home'])
if not home.is_absolute() or not home.is_dir():
    raise RuntimeError('Missing audited offline HF root')
print(os.fspath(home))
PY
)"
export HF_HOME
"$PY" -B -m torch.distributed.run --standalone --nproc_per_node=1 \
    xr1/tools/train_tcp_expanded.py --receipt "$RECEIPT" --run-root "$RUN" &
child=$!
while :; do
    set +e
    wait "$child"
    status=$?
    set -e
    if kill -0 "$child" 2>/dev/null; then continue; fi
    break
done
if (( status != 0 )); then exit "$status"; fi
test -s "$RUN/final_receipt.json"
(cd "$RUN" && sha256sum -c final_receipt.json.sha256)
