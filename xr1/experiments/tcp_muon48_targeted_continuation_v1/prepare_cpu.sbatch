#!/usr/bin/env bash
#SBATCH --job-name=xr1_tcp_muon48_cpu
#SBATCH --account=thes2452
#SBATCH --partition=c23ms
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=04:00:00
set -Eeuo pipefail
umask 077
[[ $# == 2 ]]
export CUDA_VISIBLE_DEVICES=
unset WORLD_SIZE RANK LOCAL_RANK
source "$1/xr1/experiments/tcp_muon48_targeted_continuation_v1/claix_environment.sh" "$1"
exec "$XR1_PY" -B xr1/tools/prepare_tcp_continuation.py --output "$2"
