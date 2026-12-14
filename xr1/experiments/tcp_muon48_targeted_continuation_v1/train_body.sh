#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
[[ $# == 4 ]]
source "$1/xr1/experiments/tcp_muon48_targeted_continuation_v1/claix_environment.sh" "$1"
PREP="$(realpath -e "$2")"
RUN="$(realpath -m "$3")"
[[ "$RUN" == "$3" && ! -e "$RUN" && ! -e "$RUN.STOP_REQUESTED" ]]
export XR1_TCP_ALLOCATION_START="${SLURM_JOB_START_TIME:-$(date +%s)}"
trap 'if [[ ! -e "$RUN.STOP_REQUESTED" ]]; then (set -o noclobber; : > "$RUN.STOP_REQUESTED"); fi; printf "SLURM_USR1=RECEIVED\n"' USR1
"$XR1_PY" -B -m torch.distributed.run --standalone --nproc_per_node=1 \
    xr1/tools/train_tcp_continuation.py --preparation "$PREP" --run-root "$RUN" --common-sha256 "$4" &
child=$!
while :; do
    set +e
    wait "$child"
    status=$?
    set -e
    if kill -0 "$child" 2>/dev/null; then continue; fi
    break
done
if (( status != 0 )); then exit "$status"; fi
(cd "$RUN" && sha256sum -c final_receipt.json.sha256 training-evidence.zip.sha256)
