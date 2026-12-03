#!/usr/bin/env bash
set -euo pipefail

python=${1:?Pass the 5090 DOP interpreter}
official=${2:?Pass the SMS author checkout}
compat=${3:?Pass the DOP compatibility directory}
anchors=${4:?Pass the archived Listener–Speaker episode anchors}
output=${5:?Pass the comparison output directory}

export PYTHONPATH="$compat${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p "$output"
exec 9>"$output/run.lock"
flock -n 9
checkout="$output/sms_corrected"
if [[ ! -d "$checkout" ]]; then
    mkdir "$checkout"
    cp -a "$official/src" "$official/listener_speaker" "$checkout/"
    "$python" - "$checkout/src/learners/sms_learner.py" <<'PY'
import sys
from pathlib import Path

learner = Path(sys.argv[1])
source = learner.read_text()
for tensor in ("inputs", "smvs"):
    original = f"th.cat({tensor}, dim=0)"
    aligned = f"th.stack({tensor}, dim=1)"
    if source.count(original) == 1:
        source = source.replace(original, aligned)
    elif source.count(aligned) != 1:
        raise ValueError(f"Unrecognized SMS packing for {tensor}")
learner.write_text(source)
PY
fi

train_arm() {
    local arm=$1 seed=$2 root="$output/seed$2"
    if [[ -s "$root/$arm/done.json" ]]; then return; fi
    if [[ -e "$root/$arm" ]]; then
        mv "$root/$arm" "$root/$arm.attempt-$(date +%s)"
    fi
    "$python" native_listener_dop.py "$checkout" "$root" "$arm" --seed "$seed" \
        --full-budget --device cuda > "$root/$arm.log" 2>&1
}

for seed in 17 29 43; do
    root="$output/seed$seed"
    mkdir -p "$root"
    train_arm native_varsms "$seed" & sms_pid=$!
    train_arm oracle1 "$seed" & oracle_pid=$!
    failure=0
    wait "$sms_pid" || failure=1
    wait "$oracle_pid" || failure=1
    if (( failure )); then exit 1; fi
    "$python" native_listener_dop.py "$checkout" "$root" evaluate_followup > "$root/eval.log" 2>&1
    "$python" - "$root/paired" "$anchors" <<'PY'
import json
from pathlib import Path
import sys

paired, anchors = map(Path, sys.argv[1:])
for index in range(128):
    filename = f"{index:03}.json"
    reference = json.loads((anchors / filename).read_text())["full"]["initial"]
    result = json.loads((paired / filename).read_text())
    assert all(row["initial"] == reference for row in result.values()), filename
    assert result["oracle1"]["bytes"] == 32 * result["oracle1"]["steps"], filename
PY
    printf 'Seed %d comparison complete\n' "$seed"
done
