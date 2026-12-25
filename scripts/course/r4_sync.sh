#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
if [[ -f .cluster.env ]]; then source .cluster.env; fi
: "${SPIRE_HOST:?Set SPIRE_HOST}" "${SPIRE_WORKSPACE:?Set SPIRE_WORKSPACE}"
dst=results/course-r4signed
mkdir -p "$dst"
rsync -a --exclude=/src/ --exclude=/extension/src/ --exclude=/extension/locks/ --exclude="/extension/play/*/logs/" --exclude=/locks/ --exclude=/smoke/ --exclude='*.pt' --exclude='*.lock' --exclude='*.dispatch' --exclude='/play/*/logs/' --exclude='.*.tmp' "$SPIRE_HOST:$SPIRE_WORKSPACE/runs/course-r4signed-1224/" "$dst/"
python3 - <<'PY'
from pathlib import Path
import datetime,json,hashlib
root=Path('results/course-r4signed')
def read(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
state=read(root/'status.json')
print(state['updated_utc'],'finished',state['finished'],'stopped',state['stopped'],'active',{g:a['job'] for g,a in state['active'].items()},'failures',state['failures'])
data={}
for a,v in state['evaluation'].items():
 logs=sorted((root/'logs').glob('train-'+a+'-*.log'))
 if not logs:continue
 progress=[]
 for row in logs[-1].read_text().splitlines():
  if row.startswith('{'):
   try:r=json.loads(row)
   except ValueError:continue
   if r.get('event')=='progress':progress.append(r)
 print(a,logs[-1].name)
 if progress:
  p=progress[-1];print('updates',p['updates'],'/26896','loss',round(p['loss'],5))
  first=progress[max(0,len(progress)-21)]
  if first!=p:
   sec=(p['seconds']-first['seconds'])/(p['updates']-first['updates'])
   print('recent seconds per update',round(sec,4),'remaining training hours',round(sec*(26896-p['updates'])/3600,2))
 else:print(logs[-1].read_text().splitlines()[-1:] or ['startup'])
 if v.get('error'):print(v['error'])
 data[a]={}
 if not v['checkpoint_sha256']:continue
 for i in range(840001,840513,16):
  d=root/'play'/a; f=d/f'{i}.json'
  if not f.exists():continue
  r=read(d/f'{i}.receipt.json');rows=read(f)
  if (r['rows_sha256']!=digest(f) or r['arm']!=a or r['sha256']!=v['checkpoint_sha256'] or
      r['manifest_sha256']!=digest(d.parent/'manifest.json') or sorted(map(int,rows))!=list(range(i,i+16)) or
      any(row['cap_timeout'] is not False or type(row['win'])!=bool for row in rows.values())):raise ValueError(f)
  data[a].update({k:row['win'] for k,row in rows.items() if int(k)<=840500})
 print('evaluation wins',sum(data[a].values()),'/',len(data[a]))
if (root/'paired.json').exists():print(read(root/'paired.json')['matched'])
PY
python3 - <<'PY'
import json
from pathlib import Path
d=Path('results/course-r4signed/extension')
for name in ('decision','status','paired'):
 f=d/(name+'.json')
 if not f.exists():continue
 r=json.loads(f.read_bytes())
 if name=='status':print('extension batches /31',{a:c['groups_committed'] for a,c in r['evaluation'].items()},r['failures'],'stopped',r['stopped'])
 elif name=='paired':print({k:r[k]['wins'] for k in ('first500','second500','pooled1000')})
 else:print('selected',r['selected'])
PY
