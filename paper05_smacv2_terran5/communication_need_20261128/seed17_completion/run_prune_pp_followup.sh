#!/usr/bin/env bash
# Run from the directory holding the archived seed17 runs and Python sources.
set -euo pipefail
out=${1:?Pass the CondPrune output directory}
checkout=${2:?Pass the SMS author checkout}
python=${3:?Pass the original PP Python interpreter}
t2=${4:?Pass the T2MAC agent source}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1

wait_training() {
    local path=$1 pid stat
    pid=$(cat "$path.pid")
    until [[ -s "$path/done.json" ]]; do
        stat=$(awk '{print $3}' "/proc/$pid/stat" 2>/dev/null) || break
        [[ "$stat" != Z ]] || break
        sleep 6
    done
    [[ -s "$path/done.json" ]]
}

run_seed() {
    local seed=$1 dir="$out/pp-$1"
    if [[ $seed == 17 ]]; then
        wait_training "$dir/condprune"
    else
        wait_training "$dir/full500"
        "$python" evaluate_prune_pp.py "$dir" "$seed" signal_audit --screen > "$dir/screen.log" 2>&1
        if ! "$python" -c 'import json, sys; sys.exit(not json.load(open(sys.argv[1]))["passed"])' \
                 "$dir/screen/result.json"; then
            printf 'Seed %s missed the prospectively specified 100/512 gate.\n' "$seed"
            return 0
        fi
        for group in "full800 random2 sms2" "tarmac t2mac condprune"; do
            local arm train_arm pid
            local -a pids=() extra=()
            for arm in $group; do
                train_arm=$arm
                if [[ $arm == full800 ]]; then train_arm=full; fi
                extra=()
                if [[ $arm == t2mac || $arm == tarmac ]]; then extra=(--t2-source "$t2"); fi
                if [[ -s "$dir/$arm/done.json" ]]; then continue; fi
                "$python" train.py pp "$train_arm" "$checkout" - "$dir/$arm" \
                    --steps 300000 --workers 8 --seed "$seed" --scope global --warm-fullcomm "$dir/full500" \
                    "${extra[@]}" > "$dir/$arm.log" 2>&1 &
                pids+=("$!")
                printf '%s\n' "$!" > "$dir/$arm.pid"
            done
            local status=0
            for pid in "${pids[@]}"; do wait "$pid" || status=1; done
            if [[ $status != 0 ]]; then return "$status"; fi
        done
    fi
    "$python" evaluate_prune_pp.py "$dir" "$seed" signal_audit > "$dir/eval.log" 2>&1
}

declare -a jobs=()
for seed in 17 29 43; do
    run_seed "$seed" > "$out/pp-$seed/followup.log" 2>&1 &
    jobs+=("$!")
done
status=0
for pid in "${jobs[@]}"; do wait "$pid" || status=1; done
exit "$status"
