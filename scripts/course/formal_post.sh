#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
export NEXT_RUN=$(dirname "$PWD") W=$(realpath ../../..)
export PYTHONPATH="$PWD:$W/python-deps:$W/spirenet-v01150/py" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
while [[ ! -s "$NEXT_RUN/play/summary.json" ]]; do sleep 30; done
exec /home/user/anaconda3/bin/python3.11 -u -m scripts.course.formal_report > "$NEXT_RUN/logs/paired.log" 2>&1
