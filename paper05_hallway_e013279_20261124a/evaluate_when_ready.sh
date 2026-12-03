#!/bin/sh
set -eu
cd "$(dirname "$0")"
regime=$1
until [ -s "${regime}_sms/final/steps.txt" ] && [ -s "${regime}_fullcomm/final/steps.txt" ]; do
  sleep 30
done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/zsh/anaconda3/envs/maexp/bin/python -u evaluate.py upstream "${regime}_sms" "${regime}_fullcomm" "${regime}_results"
touch "${regime}_results/COMPLETE"
