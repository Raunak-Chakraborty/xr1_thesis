#!/usr/bin/env bash
#SBATCH --job-name=xr1_native6_cpu
#SBATCH --account=thes2452
#SBATCH --partition=c23ms
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=06:00:00
set -Eeuo pipefail
umask 077
W="$1"
K="$W/xr1/experiments/xr1_native_tcp_motion6_v1"
shift
source "$K/claix_environment.sh" "$W"
export CUDA_VISIBLE_DEVICES=''
cd "$W"
"$XR1_PY" -B "$K/contract.py" verify
exec "$XR1_PY" -u -B "$K/qualify.py" "$@"
