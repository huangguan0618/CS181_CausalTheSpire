#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
if [[ -f .cluster.env ]]; then source .cluster.env; fi
: "${SPIRE_HOST:?Set SPIRE_HOST}" "${SPIRE_WORKSPACE:?Set SPIRE_WORKSPACE}"
rsync -a --exclude='src/' --exclude='archive/' --exclude='*.pt' --exclude='*.lock' --exclude='locks/' --exclude='play/*/logs/' --exclude='.*-*/' "$SPIRE_HOST:$SPIRE_WORKSPACE/runs/course-formal-1224/" results/course-formal/
python3 - <<'PY'
import json
s=json.load(open('results/course-formal/status.json'))
print(s['updated_utc'],s['active'])
for model,c in s['training'].items():print(model,c['committed_games'],c['expected_games'])
for arm,c in s['evaluation'].items():
 print(arm, c.get('error') or ('trained' if c['checkpoint_sha256'] else 'pending'),c['groups_committed'])
PY
