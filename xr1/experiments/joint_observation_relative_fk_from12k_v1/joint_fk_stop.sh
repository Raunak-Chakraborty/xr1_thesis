#!/usr/bin/env bash
# Shared signal handling for the two allocation wrappers.
arm_stop_marker() {
    local requested="$1" parent="$2" id="$3"
    parent="$(realpath -e "$parent")"
    [[ "$(realpath -e "$(dirname "$requested")")" == "$parent" && "$(basename "$requested")" == "$id" ]] || return 2
    RUN="$parent/$id"
    export XR1_JOINT_SIGNAL_PATH="$RUN.STOP_REQUESTED"
    [[ ! -e "$RUN" && ! -L "$RUN" && ! -e "$XR1_JOINT_SIGNAL_PATH" && ! -L "$XR1_JOINT_SIGNAL_PATH" ]] || return 2
    trap 'wait_interrupted=1; if [[ ! -e "$XR1_JOINT_SIGNAL_PATH" ]]; then (set -o noclobber; : > "$XR1_JOINT_SIGNAL_PATH") || [[ -f "$XR1_JOINT_SIGNAL_PATH" ]]; fi' USR1
}

wait_for_training() {
    local child="$1" status
    while :; do
        wait_interrupted=0
        if wait "$child"; then return 0; else status=$?; fi
        if (( wait_interrupted && status > 128 )); then continue; fi
        return "$status"
    done
}
