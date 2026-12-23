#!/usr/bin/env bash
#SBATCH --job-name=xr1_muon_l2_48k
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
WT=$1
export XR1_LAST2_PREP=$2 XR1_FRESH_RUN_ROOT=$3 XR1_SOURCE_COMMIT=$4
MODE=$5
RESUME=${6:-}
K="$WT/xr1/experiments/xr1_motion_muon_l2_48k_ablation_v1"
[[ "$(git -C "$WT" rev-parse HEAD)" == "$XR1_SOURCE_COMMIT" ]]
source "$K/claix_environment.sh" "$WT"
export XR1_LAST2_SEGMENT="$XR1_FRESH_RUN_ROOT/segments/$SLURM_JOB_ID"
exec 9>"$XR1_FRESH_RUN_ROOT/.train.lock"
flock -n 9
mkdir "$XR1_LAST2_SEGMENT"
trap 'touch "$XR1_LAST2_SEGMENT/STOP_REQUESTED"; echo "SLURM_STOP_SIGNAL=RECEIVED"' USR1
"$XR1_PY" -B "$K/operations.py" receipt "$XR1_LAST2_PREP"
CMD=("$XR1_PY" -B -m torch.distributed.run --standalone --nproc_per_node=1 "$K/train.py" --mode "$MODE")
if [[ "$MODE" == resume ]]; then
    [[ -n "$RESUME" ]]
    CMD+=(--resume-ckpt "$RESUME")
else
    [[ "$MODE" == fresh && -z "$RESUME" ]]
fi
log="$XR1_LAST2_SEGMENT/training.log"
"${CMD[@]}" > "$log" 2>&1 &
child=$!
while :; do
    set +e
    wait "$child"
    rc=$?
    set -e
    if kill -0 "$child" 2>/dev/null; then
        continue
    fi
    break
done
if (( rc != 0 )); then
    tail -n 100 "$log"
    exit "$rc"
fi
grep '^LONGRUN_FINAL_RECEIPT=' "$log"
echo 'CLAIX_INFERENCE_RUNS=0'
