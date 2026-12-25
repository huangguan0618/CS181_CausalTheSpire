#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../../.."
exec >>logs/driver.log 2>&1
date -Is
sha256sum -c frozen.sha256
bash src/scripts/course/r4_env.sh
bash src/scripts/course/r4_env.sh r4_report
date -Is
