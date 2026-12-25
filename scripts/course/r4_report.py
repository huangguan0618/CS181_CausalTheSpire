"""Audit fixed panels, then pair with frozen historical checkpoints."""
import json,os,sys
from pathlib import Path
from scripts.course import next_play as p
from scripts.course.report_audit import audit_execution,file_sha
from scripts.course.tune_report import pair,holm

def read_panel(root,name,sha,audit):
    manifest=root/'manifest.json'
    protocol=p.read_json(manifest)
    if (protocol['seeds']!=p.SEEDS or protocol['scored_seeds']!=p.SEEDS[:500]
        or protocol['width']!=16 or protocol['groups']!=p.GROUPS
        or protocol['character']!='IRONCLAD' or protocol['ascension']!=10):
        raise ValueError('panel mismatch')
    d=root/name
    ident=p.read_json(d/'manifest.json')
    if ident!={'arm':name,'sha256':sha}:raise ValueError('identity: '+name)
    rows={}
    for seeds in p.GROUPS:
        f,r=p.group_files(d,seeds)
        rows.update(p.read_group(f,r,seeds,p.group_identity(ident,seeds,manifest)))
        audit_execution(p.read_json(r),audit)
    return [int(rows[str(i)]['win']) for i in p.SEEDS[:500]]

def main():
    root,plan=p.configure()
    old=root/'refs/play'
    ref=p.read_json(root/'refs/dagger.json')
    digests={'R3':ref['base_sha256']}
    for i,k in [(3,'R4U'),(4,'R4')]:
        r=p.read_json(root/f'refs/arm-{i}.json')
        if (r['updates'],r['samples'])!=(26896,1721292):raise ValueError(k)
        digests[k]=r['checkpoint_sha256']
    audit={}
    data={n:read_panel(old,n,h,audit) for n,h in digests.items()}
    wins={n:sum(v) for n,v in data.items()}
    if wins!={'R3':379,'R4U':414,'R4':417}:raise ValueError(wins)
    if '--refs-only' in sys.argv:
        print(wins,audit);return
    play=root/'play'
    base,cur=[p.read_json(d/'manifest.json') for d in (old,play)]
    for key in set(base)|set(cur):
        if key not in ('source_sha256','arms') and base.get(key)!=cur.get(key):
            raise ValueError('different evaluation field: '+key)
    for key in set(base['source_sha256'])|set(cur['source_sha256']):
        if key not in ('ours_play.py','next_play.py','mille_low.py') and base['source_sha256'].get(key)!=cur['source_sha256'].get(key):
            raise ValueError(key)
    scores=p.read_json(play/'summary.json')
    for a,c in plan.items():
        d=root/'train'/a
        r=p.read_json(d/'checkpoint.json')
        if (any(r[k]!=c[k] for k in ['updates','samples_seen','parent_sha256'])
            or r['sha256']!=file_sha(d/(a+'.pt')) or r['parent_sha256']!=digests['R3']):
            raise ValueError(a)
        data[a]=read_panel(play,a,r['sha256'],audit)
        if sum(data[a])!=scores['arms'][a]['wins']:raise ValueError(a)
    tests={a+' vs '+c['baseline']:pair(data[a],data[c['baseline']]) for a,c in plan.items()}
    for name,adj in holm({k:v['p'] for k,v in tests.items()}).items():tests[name]['holm_p']=adj
    extra={a+' vs '+b:pair(data[a],data[b]) for a in plan for b in [*digests,'R4WSigned']
           if b!=a and a+' vs '+b not in tests}
    report=dict(n=500,wins={n:sum(v) for n,v in data.items()},matched=tests,descriptive=extra,
                archived_references=list(digests),execution=audit)
    tmp=root/'.paired.tmp'
    tmp.write_text(json.dumps(report,indent=2)+'\n')
    tmp.replace(root/'paired.json')
    print(report['wins'],tests)
if __name__=='__main__':main()
