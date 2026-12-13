#!/usr/bin/env bash
# Independent CPU retry only; no GPU submission. Safe to rerun to monitor/export.
set -Eeuo pipefail
umask 077
trap 'rc=$?; echo "ERROR line=$LINENO status=$rc" >&2' ERR
fail() { echo "ERROR: $*" >&2; exit 1; }
E=joint_observation_relative_fk_from12k_v1
B=/home/zk443626/robotics_thesis
H=/hpcwork/zk443626/robotics_thesis
W="$B/worktrees/xr1_$E"
K="$W/xr1/experiments/$E"
P="$H/preparations/$E/shared-001"
L="$H/preparations/$E/slurm"
I="$H/transfer/$E"
X="$H/exports/$E"
OLD_JOB=6529288
OLD_COMMIT=217e10ce3329f056a9950fd3c48405de2e0c5c30
SOURCE_SHA=${1:?Pass independently reviewed child manifest digest}
OUT="$X/XR1_JOINT_FK_CPU_AFTER_6529288.zip"
[[ "$(id -un)" == zk443626 ]] || fail 'Run on CLAIX.'
[[ "$SOURCE_SHA" =~ ^[0-9a-f]{64}$ ]] || fail 'Malformed source checksum.'
cd "$W"
COMMIT=$(git rev-parse HEAD)
[[ "$(git rev-parse HEAD^)" == "$OLD_COMMIT" ]] || fail 'Unexpected source lineage.'
[[ -z "$(git status --porcelain)" ]] || fail 'Dirty source checkout.'
printf '%s  SOURCE.child.sha256\n' "$SOURCE_SHA" | sha256sum -c -
sha256sum -c SOURCE.child.sha256 --quiet
(cd "$I"; printf '%s  %s\n' \
  99d8247e2c9c0a43a02e4524dbbff83a81166fd4b5d2b2bad0cae9b98fb951e7 XR1_M1013_FK_EVIDENCE_20261213_191731.zip \
  809bb4c075936672c3fb199febd8acd74339b7c739d7e616dbb56bc048a3e4c5 doosan_converter_29776c5_20261211.tar.gz | sha256sum -c -)
mkdir -p "$L" "$X"
exec 9>"$L/independent-submit.lock"
flock -n 9 || fail 'Another submission is active.'
if [[ -s "$L/independent.jobid" ]] && [[ "$(cat "$L/independent.jobid")" == "$OLD_JOB" ]]; then
  sacct -X -n -P -j "$OLD_JOB" --format=JobIDRaw,State,ExitCode | grep -Fx "$OLD_JOB|OUT_OF_MEMORY|0:125"
  if [[ -e "$P" ]]; then
    [[ ! -e "$P.failed-$OLD_JOB" ]] || fail 'Old preparation archive already exists; inspect before moving.'
    mv -- "$P" "$P.failed-$OLD_JOB"
  fi
  [[ ! -e "$L/independent.failed-$OLD_JOB.jobid" ]] || fail 'Old job ID archive already exists.'
  mv -- "$L/independent.jobid" "$L/independent.failed-$OLD_JOB.jobid"
  echo "FAILED_JOB_PRESERVED=$OLD_JOB"
fi
if [[ -s "$L/independent.jobid" ]]; then
  J=$(cat "$L/independent.jobid")
  [[ "$J" =~ ^[0-9]+$ && "$J" != "$OLD_JOB" ]] || fail 'Unexpected recorded retry ID.'
  echo "EXISTING_RETRY_JOB_REUSED=$J"
else
  [[ ! -e "$P" ]] || fail 'Preparation exists without recorded retry job.'
  ACTIVE=$(squeue -h -u "$USER" -n xr1_joint_fk_shared_cpu -o '%i')
  [[ -z "$ACTIVE" ]] || fail "CPU job already queued: $ACTIVE"
  bash -n "$K/qualify_joint_fk_cpu.sbatch"
  J=$(sbatch --parsable --account=thes2452 --partition=c23ms --nodes=1 --ntasks=1 \
    --cpus-per-task=16 --mem=192G --time=04:00:00 --chdir="$W" \
    --output="$L/independent-%j.out" --error="$L/independent-%j.err" \
    "$K/qualify_joint_fk_cpu.sbatch" "$P" "$SOURCE_SHA" "$I")
  J=${J%%;*}
  [[ "$J" =~ ^[0-9]+$ ]] || fail "Unexpected sbatch response: $J"
  printf '%s\n' "$J" > "$L/independent.jobid"
fi
flock -u 9; exec 9>&-
echo "CPU_JOB_ID=$J"
echo 'CPU_SUBMISSION=PASS; GPU_JOBS_SUBMITTED=0'
squeue --start -j "$J" || true
while :; do
  ACCOUNTING=$(sacct -X -n -P -j "$J" --format=JobIDRaw,State%32,ExitCode 2>/dev/null || true)
  STATE=$(awk -F'|' -v j="$J" '$1==j {print $2}' <<< "$ACCOUNTING")
  case "$STATE" in COMPLETED|FAILED|TIMEOUT|CANCELLED*|OUT_OF_MEMORY|NODE_FAIL|PREEMPTED|BOOT_FAIL|DEADLINE|REVOKED) break;; esac
  date -Is
  squeue -j "$J" -o '%.12i %.10P %.12T %.12M %.19S %.19e %R' 2>/dev/null || true
  if [[ -f "$L/independent-$J.out" ]]; then tail -n 8 "$L/independent-$J.out"; fi
  if [[ -s "$L/independent-$J.err" ]]; then tail -n 5 "$L/independent-$J.err"; fi
  sleep 30
done
printf '%s\n' "$ACCOUNTING"
# Export even if the Python qualification or post-run receipt check failed.
EV=$(mktemp -d "$X/.cpu_retry_${J}_XXXXXXXX")
mkdir "$EV/logs"
printf '%s\n' "$J" > "$EV/new_jobid.txt"
printf '%s\n' "$ACCOUNTING" > "$EV/job_accounting.txt"
sacct -j "$J" -P --format=JobID,State,Elapsed,Timelimit,ExitCode,MaxRSS,NodeList > "$EV/full_slurm_accounting.txt" || true
VALIDATION_RC=99
if grep -Fxq "$J|COMPLETED|0:0" <<< "$ACCOUNTING"; then
  set +e
  (set -Eeuo pipefail; export CUDA_VISIBLE_DEVICES=''; source "$K/claix_environment.sh";
    "$XR1_PY" -B "$W/xr1/tools/prepare_joint_fk.py" validate-only --preparation "$P" --source-sha256 "$SOURCE_SHA") \
    > "$EV/receipt_validation.log" 2>&1
  VALIDATION_RC=$?
  set -e
else
  echo CPU_JOB_UNSUCCESSFUL > "$EV/receipt_validation.log"
fi
printf '%s\n' "$VALIDATION_RC" > "$EV/receipt_validation_exit_code.txt"
for f in "$L/independent-$J.out" "$L/independent-$J.err" "$L/independent.jobid"; do
  if [[ -f "$f" ]]; then cp -- "$f" "$EV/logs/"; fi
done
if [[ -d "$P" ]]; then
  mkdir "$EV/preparation"
  rsync -a --no-links --exclude='*.ckpt*' --exclude='*.pt' --exclude='*.pth' --exclude='*.safetensors' "$P/" "$EV/preparation/"
fi
cp "$W/REVIEW.md" "$W/RUNBOOK.md" "$W/SOURCE.child.sha256" "$K/variant_specs.json" "$EV/"
printf '%s\n' "$COMMIT" > "$EV/git_commit.txt"
printf '%s\n' "$SOURCE_SHA" > "$EV/child_source_sha256.txt"
if [[ "$VALIDATION_RC" == 0 ]]; then
  (cd "$P"; sha256sum common.json joint-control-001/recipe.json joint-fk-001/recipe.json) | tee "$EV/recipe_hashes.txt"
  echo 'INDEPENDENT_CPU_QUALIFICATION=PASS'
else
  echo 'INDEPENDENT_CPU_QUALIFICATION=NOT_PASSED'
  if [[ -f "$P/qualification_failure.json" ]]; then cat "$P/qualification_failure.json"; fi
fi
if [[ -f "$OUT" && -f "$OUT.sha256" ]]; then
  [[ "$(unzip -p "$OUT" new_jobid.txt)" == "$J" ]] || fail 'Existing export belongs to another job.'
  (cd "$X"; sha256sum -c "$(basename "$OUT").sha256")
else
  [[ ! -e "$OUT" && ! -e "$OUT.sha256" ]] || fail 'Partial prior export exists; inspect before replacing.'
  TMPZIP="$X/.XR1_CPU_${J}_$(date +%s).zip"
  (cd "$EV"; find . -type f ! -path './SHA256SUMS' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
    sha256sum -c SHA256SUMS --quiet; zip -q -r "$TMPZIP" .)
  unzip -tq "$TMPZIP"
  mv -- "$TMPZIP" "$OUT"
  (cd "$X"; sha256sum "$(basename "$OUT")" > "$(basename "$OUT").sha256"; sha256sum -c "$(basename "$OUT").sha256")
fi
ls -lh "$OUT" "$OUT.sha256"
printf '\nCPU_JOB_ID=%s\nCPU_JOB_STATE=%s\nCPU_RECEIPT_VALIDATION_RC=%s\nUPLOAD_ZIP=%s\nUPLOAD_SHA256=%s.sha256\nEVIDENCE_EXPORT=PASS\nGPU_JOBS_SUBMITTED=0\n' "$J" "$STATE" "$VALIDATION_RC" "$OUT" "$OUT"
