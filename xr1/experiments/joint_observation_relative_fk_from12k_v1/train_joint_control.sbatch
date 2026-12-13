#!/usr/bin/env bash
#SBATCH --job-name=xr1_joint_control_001
#SBATCH --account=thes2452
#SBATCH --partition=c23g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=11:30:00
#SBATCH --signal=B:USR1@1200
source /home/zk443626/robotics_thesis/worktrees/xr1_joint_observation_relative_fk_from12k_v1/xr1/experiments/joint_observation_relative_fk_from12k_v1/train_common.sh "$@" "joint-control-001" "11:30:00"
