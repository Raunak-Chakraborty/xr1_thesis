#!/usr/bin/env bash
#SBATCH --job-name=xr1_joint_last1
#SBATCH --account=thes2452
#SBATCH --partition=c23g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=23:45:00
#SBATCH --signal=B:USR1@2700
set -Eeuo pipefail
umask 077
: "${SLURM_JOB_ID:?Run only within the reviewed CLAIX H100 allocation}"
: "${XR1_JOINT_PREFLIGHT_SHA256:?Set approved finalized CPU preflight hash}"
source xr1/experiments/joint_observation_relative_v1/claix_environment.sh
trap 'if [[ -f "$XR1_NEW_RUN_ROOT/launch.json" ]]; then touch "$XR1_NEW_RUN_ROOT/STOP_REQUESTED"; fi' USR1
"$XR1_PYTHON" -B -m torch.distributed.run --standalone --nproc_per_node=1 \
    xr1/tools/run_joint_relative_longrun.py --run-root "$XR1_NEW_RUN_ROOT" &
child=$!
while :; do
    set +e
    wait "$child"
    status=$?
    set -e
    if ! kill -0 "$child" 2>/dev/null; then
        break
    fi
done
exit "$status"
