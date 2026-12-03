#!/usr/bin/env bash
# Run at the directory containing the seed17 reference and experiment sources.
set -euo pipefail

output=${1:?Pass the output directory}
checkout=${2:?Pass the SMS author checkout}
legacy=${3:?Pass the original PP and DOP Python interpreter}
modern=${4:?Pass the 5090 DOP Python interpreter}
t2_source=${5:?Pass the author T2MAC agent source}
compat=${6:?Pass the modern DOP compatibility directory}

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
unset PYTHONPATH
mkdir -p "$output"
exec 9>"$output/orchestrator.lock"
flock -n 9
declare -A existing_job

alive() {
    local stat
    stat=$(awk '{print $3}' "/proc/$1/stat" 2>/dev/null) || return 1
    [[ "$stat" != Z ]]
}

start_train() {
    local folder=$1 log=$2
    shift 2
    if [[ -s "$folder/done.json" ]]; then
        printf '%s already completed\n' "$folder"
        return
    fi
    if [[ -s "$folder.pid" ]] && alive "$(cat "$folder.pid")"; then
        local running
        running=$(cat "$folder.pid")
        existing_job[$running]=$folder
        jobs_now+=("$running")
        printf '%s continuing with process %s\n' "$folder" "$running"
        return
    fi
    if [[ -e "$folder" || -e "$log" ]]; then
        local suffix
        suffix="$(date +%s)"
        if [[ -e "$folder" ]]; then mv "$folder" "$folder.attempt-$suffix"; fi
        if [[ -e "$log" ]]; then mv "$log" "$log.attempt-$suffix"; fi
    fi
    "$@" 9>&- > "$log" 2>&1 &
    printf '%s\n' "$!" > "$folder.pid"
    jobs_now+=("$!")
}

join_jobs() {
    local pid failed=0
    for pid in "$@"; do
        if [[ -v existing_job[$pid] ]]; then
            while alive "$pid" && [[ ! -s "${existing_job[$pid]}/done.json" ]]; do sleep 12; done
            if [[ ! -s "${existing_job[$pid]}/done.json" ]]; then failed=1; fi
            unset 'existing_job[$pid]'
        elif ! wait "$pid"; then
            printf 'Training process %s failed\n' "$pid" >&2
            failed=1
        fi
    done
    return "$failed"
}

for seed in 29 43; do
    root="$output/seed$seed"
    pp="$root/pp"
    ls="$root/listener"
    mkdir -p "$pp" "$ls"
    printf 'Seed %s starting at %s\n' "$seed" "$(date -Is)"
    jobs_now=()
    for arm in zero full; do
        start_train "$ls/$arm" "$ls/$arm.log" "$legacy" native_listener_dop.py \
            "$checkout" "$ls" "$arm" --seed "$seed" --full-budget
    done
    for arm in random2 sms2 signaling_gate; do
        card=0
        if [[ "$arm" == signaling_gate ]]; then card=1; fi
        start_train "$ls/$arm" "$ls/$arm.log" env PYTHONPATH="$compat" CUDA_VISIBLE_DEVICES="$card" \
            "$modern" native_listener_sparse.py "$checkout" "$ls" "$arm" --device cuda --seed "$seed"
    done
    dop_jobs=("${jobs_now[@]}")
    jobs_now=()
    start_train "$pp/zero" "$pp/zero.log" "$legacy" train.py pp zero "$checkout" - "$pp/zero" \
        --steps 500000 --workers 8 --seed "$seed"
    start_train "$pp/full500" "$pp/full500.log" "$legacy" train.py pp full "$checkout" - "$pp/full500" \
        --steps 500000 --workers 8 --seed "$seed"
    join_jobs "${jobs_now[@]}"
    for group in "full800 random2 sms2" "tarmac t2mac signaling_gate"; do
        jobs_now=()
        for arm in $group; do
            trainer_arm=$arm
            if [[ "$arm" == full800 ]]; then trainer_arm=full; fi
            extra=()
            if [[ "$arm" == t2mac || "$arm" == tarmac ]]; then extra=(--t2-source "$t2_source"); fi
            start_train "$pp/$arm" "$pp/$arm.log" "$legacy" train.py pp "$trainer_arm" "$checkout" - "$pp/$arm" \
                --steps 300000 --workers 8 --seed "$seed" --scope global --warm-fullcomm "$pp/full500" "${extra[@]}"
        done
        join_jobs "${jobs_now[@]}"
    done
    if [[ ! -s "$pp/paired/result.json" ]]; then
        "$legacy" evaluate_pp_multiseed.py "$pp" "$seed" signal_audit > "$pp/evaluation.log" 2>&1
    fi
    printf 'Seed %s PP locked evaluation complete\n' "$seed"
    join_jobs "${dop_jobs[@]}"
    if [[ ! -s "$ls/paired/result.json" ]]; then
        if [[ ! -s "$ls/anchors/result.json" ]]; then
            "$legacy" native_listener_dop.py "$checkout" "$ls" evaluate > "$ls/anchor_evaluation.log" 2>&1
            # Separate the anchor results before evaluating the sparse arms.
            mv "$ls/paired" "$ls/anchors"
        fi
        env PYTHONPATH="$compat" "$modern" native_listener_sparse.py "$checkout" "$ls" evaluate \
            --anchors "$ls/anchors" > "$ls/evaluation.log" 2>&1
    fi
    if [[ ! -s "$ls/ablation/result.json" ]]; then
        env PYTHONPATH="$compat" "$modern" listener_signal_audit.py "$checkout" "$ls" "$ls/ablation" \
            > "$ls/ablation.log" 2>&1
    fi
    printf 'Seed %s complete at %s\n' "$seed" "$(date -Is)"
done

env PYTHONPATH="$compat" "$modern" summarize_final_multiseed.py "$output" . > "$output/summary.log" 2>&1
tar -czf "$output/final_artifacts.tar.gz" -C "$output" final
printf 'All final experiments were evaluated and archived at %s\n' "$(date -Is)"
