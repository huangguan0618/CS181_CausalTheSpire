#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
if [[ -f .cluster.env ]]; then source .cluster.env; fi
: "${SPIRE_HOST:?Set SPIRE_HOST}" "${SPIRE_WORKSPACE:?Set SPIRE_WORKSPACE}"
dst=results/course-r4p1
mkdir -p "$dst"
remote=$SPIRE_HOST
path=$SPIRE_WORKSPACE/runs/course-r4p1-1225
rsync -a --exclude='src/' --exclude='locks/' --exclude='*.pt' --exclude='*.lock' --exclude='*.dispatch' --exclude='*/play/*/logs/' --exclude='play/*/logs/' --exclude='collect/*/logs/' --exclude='collect/games/*/rows.json' --exclude='*.tmp' "$remote:$path/" "$dst/"
python3 - <<'PY'
from pathlib import Path
import json, time, collections, hashlib
root=Path('results/course-r4p1')
def read(f):return json.loads(f.read_bytes())
games=sorted((read(f) for f in (root/'collect/games').glob('*/receipt.json')),key=lambda r:r['ended'])
if games:
 start=min(r['ended']-r['total_sec'] for r in games)
 print('games',len(games),'of 960','nonzero games',sum(any(r['deltas']) for r in games),
       'nodes',collections.Counter(v for r in games for v in r['deltas']))
 print('by gpu',collections.Counter(r['gpu'] for r in games),'elapsed h',round((time.time()-start)/3600,2))
 if not (root/'collect/complete.json').exists():
  for period in (900,3600,time.time()-start):
   elapsed=min(period,time.time()-start)
   n=sum(r['ended']>=time.time()-elapsed for r in games)
   if n:print('last seconds',int(elapsed),'games/h',round(n*3600/elapsed,2),'remaining h',round((960-len(games))*elapsed/n/3600,2))
for d in [root,root/'extension']:
 for name in ('decision','status','paired'):
  f=d/(name+'.json')
  if not f.exists():continue
  obj=read(f)
  if name!='status':
   print(d,name,obj.get('pooled1000',obj));continue
  print(d,obj['updated_utc'],obj['active'],obj['failures'],'stopped',obj['stopped'])
  for a,v in obj['evaluation'].items():
   rows={}
   for folder in [root,d] if d!=root else [root]:
    arm=folder/'play'/a
    for f in arm.glob('[0-9]*.json'):
     if not f.stem.isdigit():continue
     receipt=read(f.with_suffix('.receipt.json'))
     assert receipt['rows_sha256']==hashlib.sha256(f.read_bytes()).hexdigest() and receipt['sha256']==v['checkpoint_sha256'] and receipt['arm']==a
     batch=read(f)
     assert sorted(map(int,batch))==list(range(int(f.stem),int(f.stem)+16))
     assert all(r['cap_timeout'] is False and type(r['win']) is bool for r in batch.values())
     rows.update({k:r['win'] for k,r in batch.items() if int(k)<=(840500 if d==root else 841000)})
   print(a,v.get('error',''),sum(rows.values()),'/',len(rows))
PY
