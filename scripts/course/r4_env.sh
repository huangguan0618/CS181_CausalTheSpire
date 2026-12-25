#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
export NEXT_RUN=$(dirname "$PWD") W=$(realpath ../../..)
export DOTNET_ROOT="$(dirname "$W")/dotnet" DOTNET_PROCESSOR_COUNT=1
export PATH="$DOTNET_ROOT:$PATH" PYTHONPATH="$PWD:$W/python-deps:$W/spirenet-v01150/py" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export SPIRE_FAST_TRAIN=1 SPIRE_TRAIN_PACK_MIB=24576 SPIRE_COLLATE_EXTENSION="$W/runs/scale-train-check-1219/spire/_native.cpython-311-x86_64-linux-gnu.so"
module=${1:-r4_queue}
if (($#)); then shift; fi
if [[ "$module" == "r4_queue" ]]; then
    mkdir -p "$NEXT_RUN/logs"
    exec >>"$NEXT_RUN/logs/queue.log" 2>&1
fi
exec /home/user/anaconda3/bin/python3.11 -u -m "scripts.course.$module" "$@"
