#!/usr/bin/env bash
#SBATCH --job-name=xr1_tcp_muon48_generalist
#SBATCH --account=thes2452
#SBATCH --partition=c23g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=09:30:00
#SBATCH --signal=B:USR1@1200
set -Eeuo pipefail
[[ "${3##*/}" == muon48-tcp-generalist-001 ]]
source "$1/xr1/experiments/tcp_muon48_targeted_continuation_v1/train_body.sh" "$@"
