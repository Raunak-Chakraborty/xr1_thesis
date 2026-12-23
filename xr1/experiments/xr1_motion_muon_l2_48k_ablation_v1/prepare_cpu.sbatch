#!/usr/bin/env bash
#SBATCH --job-name=xr1_muon_l2_cpu
#SBATCH --account=thes2452
#SBATCH --partition=c23ms
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=02:00:00
set -Eeuo pipefail
umask 077
WT=$1
PREP=$2
REV=$3
K="$WT/xr1/experiments/xr1_motion_muon_l2_48k_ablation_v1"
[[ "$(git -C "$WT" rev-parse HEAD)" == "$REV" ]]
source "$K/claix_environment.sh" "$WT"
export CUDA_VISIBLE_DEVICES=''
"$XR1_PY" -u -B "$K/qualify.py" "$PREP"
