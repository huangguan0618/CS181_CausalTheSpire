#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
export NEXT_RUN=$(dirname "$PWD") W=$(realpath ../../..)
export DOTNET_ROOT="$(dirname "$W")/dotnet" DOTNET_PROCESSOR_COUNT=1
export PATH="$DOTNET_ROOT:$PATH" PYTHONPATH="$PWD:$W/python-deps:$W/spirenet-v01150/py" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec /home/user/anaconda3/bin/python3.11 -u -m scripts.course.formal_queue >>"$NEXT_RUN/logs/queue.log" 2>&1
