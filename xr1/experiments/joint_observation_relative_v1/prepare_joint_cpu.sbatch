#!/usr/bin/env bash
#SBATCH --job-name=xr1_joint_cpu
#SBATCH --account=thes2452
#SBATCH --partition=c23ms
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=0
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=02:00:00
set -Eeuo pipefail
umask 077
: "${SLURM_JOB_ID:?Run only within the reviewed CLAIX CPU allocation}"
: "${XR1_JOINT_POLICY:?Set reviewed converter/timing/anomaly policy path}"
: "${XR1_JOINT_POLICY_SHA256:?Set approved policy SHA256}"
source xr1/experiments/joint_observation_relative_v1/claix_environment.sh
export CUDA_VISIBLE_DEVICES=
prep=xr1/tools/prepare_doosan_joint_relative.py
"$XR1_PYTHON" -B "$prep" verify-source --base-commit 3803b1f5211c3257ad691d79c11f57f39f6cf15f --evidence "$XR1_REFERENCE_EVIDENCE"
"$XR1_PYTHON" -B xr1/tests/run_joint_relative_cpu_tests.py --suite framework --receipt "$XR1_FRAMEWORK_RECEIPT"
"$XR1_PYTHON" -B "$prep" audit --train-root "$XR1_TRAIN_ROOT" --reference-evidence "$XR1_REFERENCE_EVIDENCE" --output "$XR1_NEW_AUDIT_DIR"
"$XR1_PYTHON" -B "$prep" stats --audit "$XR1_NEW_AUDIT_DIR" --population natural-retained-eligible
"$XR1_PYTHON" -B "$prep" verify-schedule --audit "$XR1_NEW_AUDIT_DIR" --require-exact-job6271818
"$XR1_PYTHON" -B "$prep" check-loader --audit "$XR1_NEW_AUDIT_DIR" --workers 0 4
"$XR1_PYTHON" -B xr1/tools/run_joint_relative_longrun.py --validate-only --run-root "$XR1_NEW_RUN_ROOT"
