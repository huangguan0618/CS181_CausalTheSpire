#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../../.."
exec >>logs/p1.log 2>&1
date -Is
sha256sum -c frozen.sha256 --quiet
bash src/scripts/course/r4_env.sh p1_queue
date -Is
