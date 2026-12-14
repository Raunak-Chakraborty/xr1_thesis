#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
H=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT="/mnt/robotics_ssd/ktt_rc_robotics_thesis/xr1_offline_evaluation/job6271818_v1"
OUT="$ROOT/results/c6aa57c24628437e"
PY="$HOME/miniforge3/envs/xr1_inference_py311/bin/python"
LOGDIR="$HOME/robotics_thesis/logs/xr1_science/job6271818"
SESSION=xr1_6271818_dual476
OLDSESSION=xr1_6271818_val476
PTR="$LOGDIR/latest_dual_attempt.txt"
[[ $(id -un) == ktt_rc && -x "$PY" && -d "$OUT" ]] || { echo 'WRONG_WORKSTATION_OR_MISSING_ASSET'; exit 1; }
mountpoint -q /mnt/robotics_ssd
mkdir -p "$LOGDIR"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
latest(){ [[ -s "$PTR" ]]; local p; p=$(cat "$PTR"); [[ "$p" == "$OUT/.dual_attempt_"* && -d "$p" ]]; printf '%s\n' "$p"; }
export_results(){
    local a="$1" f
    f="$HOME/Downloads/XR1_6271818_WORKSTATION_VAL476_RESULTS_$(date +%Y%m%d_%H%M%S)_$$.zip"
    CUDA_VISIBLE_DEVICES='' "$PY" -B -u "$H/collect_fixed.py" --root "$ROOT" --output "$f" --dual-attempt "$a"
    (cd "$(dirname "$f")" && sha256sum -c "$(basename "$f").sha256")
    printf '%s\n' "$f" > "$a/export_path.txt"
    echo "UPLOAD_ZIP=$f"; echo "UPLOAD_SHA256=$f.sha256"
}
case ${1:-help} in
 launch)
    (cd "$H" && sha256sum -c SHA256SUMS)
    for s in "$SESSION" "$OLDSESSION"; do if tmux has-session -t "=$s" 2>/dev/null; then echo "ERROR=SESSION_ALREADY_EXISTS $s"; exit 1; fi; done
    a=$(mktemp -d "$OUT/.dual_attempt_XXXXXXXX")
    mkdir "$a/provenance"
    cp "$H/"{dual_driver.py,dual_common.py,persistent_worker.py,collect_fixed.py,campaign_dual.sh,original_hashes.json,SHA256SUMS} "$a/provenance/"
    printf '%s\n' "$a" > "$PTR"
    mode=${2:-persistent}; [[ "$mode" == persistent || "$mode" == legacy-only ]]
    printf -v cmd '%q ' bash "$H/campaign_dual.sh" _run "$a" "$mode"
    tmux new-session -d -s "$SESSION" "$cmd"
    echo "TMUX_SESSION=$SESSION"; echo "ATTEMPT=$a"; echo "MASTER_LOG=$a/campaign.log"
    echo "MONITOR=watch -n 15 -t bash $H/campaign_dual.sh status"
    echo 'LAUNCH=PASS (not evaluation PASS)'
    ;;
 _run)
    a=$2; mode=$3
    exec > >(tee -a "$a/campaign.log") 2>&1
    finish(){ rc=$?; trap - EXIT; printf '%s\n' "$rc" > "$a/campaign.exit_code"; echo "CAMPAIGN_EXIT_CODE=$rc"; exit "$rc"; }; trap finish EXIT
    echo "START=$(date -Is) MODE=$mode"
    args=(); [[ "$mode" != legacy-only ]] || args+=(--legacy-only)
    set +e
    CUDA_VISIBLE_DEVICES='' "$PY" -B -u "$H/dual_driver.py" --attempt "$a" "${args[@]}"
    rc=$?
    set -e
    printf '%s\n' "$rc" > "$a/inference.exit_code"
    echo "INFERENCE_EXIT_CODE=$rc"
    # Export both full and partial audited results after the driver has released its lock.
    export_results "$a"
    [[ "$rc" -eq 0 ]]
    echo 'DUAL_VAL476_AND_EXPORT=PASS'
    ;;
 status)
    a=$(latest)
    date -Is
    if tmux has-session -t "=$SESSION" 2>/dev/null; then echo 'TMUX=RUNNING'; else echo 'TMUX=NOT_RUNNING'; fi
    echo "ATTEMPT=$a"
    for f in inference.exit_code campaign.exit_code export_path.txt; do [[ ! -f "$a/$f" ]] || echo "$f=$(cat "$a/$f")"; done
    nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu,temperature.gpu --format=csv
    /usr/bin/python3 - "$OUT" "$a" <<'PYCODE'
from pathlib import Path
import sys
out,a=map(Path,sys.argv[1:]); receipts=total=0
for s in range(4000,40001,4000):
    n=f'alignment_async_muon_l1_s{s}';r=out/(n+'_audit.json');p=out/n
    if r.exists(): state='AUDITED'; c=len(list(p.glob('window_*.npz'))); receipts+=1
    else:
        dirs=[x for x in a.glob('gpu*/'+n)]+[x for x in a.glob('gpu*/legacy/'+n)]
        c=max([len(list(x.glob('window_*.npz'))) for x in dirs]+[0]);state='IN_PROGRESS_OR_PARTIAL' if dirs else 'PENDING'
    total+=c; print(f'{s:5d} {state:24s} {c:3d}/476')
print(f'AUDIT_RECEIPTS={receipts}/10   PREDICTION_FILES={total}/4760')
PYCODE
    for g in 0 1; do
        echo "===== GPU $g ====="
        if [[ -f "$a/gpu$g/worker.log" ]]; then tail -n 5 "$a/gpu$g/worker.log"; fi
        p=$(find "$a/gpu$g/legacy" -maxdepth 1 -name '*.log' -type f -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2- || true)
        [[ -z "$p" ]] || { echo "LEGACY_LOG=$p"; tail -n 4 "$p"; }
    done
    echo '===== SUPERVISOR ====='
    [[ ! -f "$a/campaign.log" ]] || tail -n 9 "$a/campaign.log"
    ;;
 export)
    a=$(latest)
    if tmux has-session -t "=$SESSION" 2>/dev/null; then echo 'ERROR=CAMPAIGN_RUNNING'; exit 1; fi
    export_results "$a"
    ;;
 final)
    a=$(latest)
    [[ -s "$a/inference.exit_code" && $(cat "$a/inference.exit_code") == 0 ]] || { echo 'INFERENCE_NOT_COMPLETE'; exit 1; }
    [[ -s "$a/campaign.exit_code" && $(cat "$a/campaign.exit_code") == 0 ]] || { echo 'CAMPAIGN_OR_EXPORT_FAILED'; exit 1; }
    f=$(cat "$a/export_path.txt"); (cd "$(dirname "$f")" && sha256sum -c "$(basename "$f").sha256")
    "$PY" -B - "$OUT/checkpoint_comparison.csv" "$f" <<'PYCODE'
import csv,sys,json,zipfile
from pathlib import Path
with zipfile.ZipFile(sys.argv[2]) as z:
    r=json.loads(z.read('RESULT_EXPORT.json')); assert r['all_ten_evaluation_receipts_verified'] and r['prediction_records']==4760,r
with open(sys.argv[1]) as f: rows=list(csv.DictReader(f))
assert len(rows)==12
print('===== VAL476 RANKING (lower MAE better) =====')
for r in sorted(rows,key=lambda x:float(x['first5_normalized_motion_mae'])):
    print(f"{r['model']:35s} norm_MAE={float(r['first5_normalized_motion_mae']):.6f}  trans_mm={float(r['first5_translation_error_mm']):.6f}  rot_deg={float(r['first5_rotation_error_deg']):.6f}  false_open_slots={r['false_open_action_count']}")
print('UPLOAD_ZIP='+sys.argv[2]);print('UPLOAD_SHA256='+sys.argv[2]+'.sha256')
PYCODE
    echo 'FINAL=PASS'
    ;;
 *) echo "Usage: $0 {launch [persistent|legacy-only]|status|export|final}"; exit 2;;
esac
