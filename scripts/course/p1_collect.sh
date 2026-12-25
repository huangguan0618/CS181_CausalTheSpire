#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
out=$(dirname "$PWD")
workspace=$(realpath ../../../..)
export DOTNET_ROOT="$(dirname "$workspace")/dotnet" DOTNET_PROCESSOR_COUNT=1
export PATH="$DOTNET_ROOT:$PATH" PYTHONPATH="$PWD:$workspace/python-deps:$workspace/spirenet-v01150/py"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
py=/home/user/anaconda3/bin/python3.11
case "${1:-}" in
  init) exec "$py" -m scripts.course.p1_collect "$out" ;;
  finish) exec "$py" -m scripts.course.p1_collect_audit "$out" --complete ;;
  group)
    pids=()
    for ((rank=0;rank<$3;rank++)); do
      "$py" -u -m scripts.course.p1_collect "$out" --workspace "$workspace" --gpu "$2" --rank "$rank" >>"$out/logs/worker-$2-$rank.log" 2>&1 &
      pids+=("$!")
      sleep 2
    done
    code=0
    for pid in "${pids[@]}"; do wait "$pid" || code=1; done
    exit "$code"
    ;;
  0|1|2|3)
    while [[ ! -e "$out/PAUSE" ]]; do
      log="$out/logs/gpu-$1-$(date +%s).log"
      if "$py" -m scripts.course.ours_launch_guard "$1" nice -n 15 ionice -c 3 bash "$PWD/scripts/course/p1_collect.sh" group "$1" "${2:-4}" >"$log" 2>&1; then
        if [[ ! -e "$out/PAUSE" ]]; then bash "$PWD/scripts/course/p1_collect.sh" finish; fi
        exit 0
      fi
      if ! grep -Eq 'occupied|yielding immediately|BlockingIOError' "$log"; then exit 1; fi
      sleep 45
    done
    ;;
  *) exit 2 ;;
esac
