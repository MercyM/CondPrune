#!/usr/bin/env bash
# One lane of the registered five-seed experiment, run from the server project.
set -euo pipefail
cd "$(dirname "$0")"
export SC2PATH="$PWD/deps/StarCraftII"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python=deps/venv/bin/python
sms_src=/home/zsh/Projects/paper05_hallway_e013279_20261124a/upstream
mkdir -p logs

for seed in "$@"; do
    case "$seed" in 17|29|43|59|71) ;; *) exit 2 ;; esac
    (
        flock -n 9 || { echo "Seed $seed already has a lane" >&2; exit 1; }
        run="results/seed$seed"
        work="results/compare$seed"
        pidfile="logs/seed$seed.pid"
        echo "$(date -Is) seed $seed training"
        if [[ ! -s "$run/final/summary.json" ]]; then
            if [[ -d "$run" ]]; then
                pid=$(cat "$pidfile")
                while [[ ! -s "$run/final/summary.json" ]]; do
                    ps -p "$pid" -o args= | grep -Fq "run.py train $sms_src deps/smacv2 $run --seed $seed" ||
                        { echo "Seed $seed stopped before final checkpoint" >&2; exit 1; }
                    sleep 45
                done
            else
                "$python" -u run.py train "$sms_src" deps/smacv2 "$run" --seed "$seed" >"logs/seed$seed.log" 2>&1 &
                pid=$!
                echo "$pid" > "$pidfile"
                wait "$pid"
            fi
        fi
        if [[ ! -s "$work/fit.json" ]]; then
            echo "$(date -Is) seed $seed fitting"
            "$python" -u compare.py fit "$sms_src" "$run" "$work" test_scenarios.json >"logs/fit$seed.log" 2>&1
        fi
        if [[ ! -s "$work/scores.json" ]]; then
            echo "$(date -Is) seed $seed paired evaluation"
            "$python" -u compare.py evaluate "$sms_src" "$run" "$work" test_scenarios.json >"logs/eval$seed.log" 2>&1
        fi
        "$python" summarize.py results "$seed"
        echo "$(date -Is) seed $seed finished"
    ) 9>"logs/seed$seed.lock"
done
