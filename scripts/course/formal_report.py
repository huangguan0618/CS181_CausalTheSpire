"""Audit panel receipts, publish paired contrasts only after full evaluation."""
import json, os
from pathlib import Path
from scripts.course import next_play as play
from scripts.course.report_audit import audit_execution
from scripts.course.tune_report import pair,holm
from scripts.course.check_causal import COHORTS,sha256

from scripts.course.formal_recover_840148 import ARM, OMIT, included

PRIMARY = [('SignedNorm','AllTeacher')]
SECONDARY = [('SignedNorm','MatchedTeacher'),('MatchedTeacher','RandomMatched'),
             ('SignedNorm','Signed'),('SignedNorm','PositiveOnly'),('SignedNorm','')]

def outcomes(root,arm,digest,audit):
    m=root/'manifest.json'
    protocol=play.read_json(m)
    if protocol['width']!=16 or protocol['seeds'][:512]!=play.SEEDS or protocol['character']!='IRONCLAD' or protocol['ascension']!=10:
        raise ValueError('panel mismatch')
    folder=root/arm
    identity=play.read_json(folder/'manifest.json')
    if identity != {'arm':arm,'sha256':digest}:
        raise ValueError(f'wrong checkpoint for {arm}')
    rows={}
    for seeds in play.GROUPS:
        seeds=included(arm,seeds)
        f,r=play.group_files(folder,seeds)
        rows.update(play.read_group(f,r,seeds,play.group_identity(identity,seeds,m)))
        batch=audit.setdefault('by_seed',{}).setdefault(str(seeds[0]),{})
        audit_execution(play.read_json(r),batch)
        # Both devices are Ampere 8.6. Only device name can vary across paired blocks.
        shared={k:v for k,v in batch['signature'].items() if k!='gpu'}
        if audit.setdefault('runtime',shared)!=shared:
            raise ValueError('runtime mismatch across seed blocks')
    return rows

def compare(a,b):
    seeds=[str(i) for i in play.SEEDS[:500] if str(i) in a and str(i) in b]
    return dict(n=len(seeds),**pair([a[i]['win'] for i in seeds],[b[i]['win'] for i in seeds]))

def main():
    root=Path(os.environ['NEXT_RUN'])
    plan=play.read_json(root/'plan.json')
    audit={}
    data={}
    for model,(digest,_) in COHORTS.items():
        data[model]=outcomes(root/'archive'/model,model,digest,audit.setdefault('archive',{}))
    for arm,config in plan.items():
        d=root/'train'/arm
        r=play.read_json(d/'checkpoint.json')
        if r['parent_sha256']!=config['parent_sha256'] or sha256(d/(arm+'.pt'))!=r['sha256']:
            raise ValueError(f'{arm} checkpoint mismatch')
        data[arm]=outcomes(root/'play',arm,r['sha256'],audit)
    if audit['runtime']!=audit['archive']['runtime']:
        raise ValueError('runtime mismatch with historical anchors')
    scored={k:[v[str(i)] for i in included(k,play.SEEDS[:500])] for k,v in data.items()}
    wins={k:sum(r['win'] for r in v) for k,v in scored.items()}
    counts={k:len(v) for k,v in scored.items()}
    exclusion={ARM:[OMIT]}
    report=dict(wins=wins,n_by_arm=counts,excluded=exclusion,execution=audit)
    report['signed_posthoc']={m+'Signed vs '+m+b:compare(data[m+'Signed'],data[m+b])
                              for m in COHORTS for b in ('','AllTeacher')}
    for key,contrasts in [('primary',PRIMARY),('exploratory',SECONDARY)]:
        stats={m+a+' vs '+m+b:compare(data[m+a],data[m+b]) for m in COHORTS for a,b in contrasts}
        for name,adj in holm({k:v['p'] for k,v in stats.items()}).items():
            stats[name]['holm_p']=adj
        report[key]=stats
    out=root/'play'
    paired=[dict(seed=i,arms={k:dict(data[k][str(i)],game_floor=data[k][str(i)]['floor'])
                               for k in plan if str(i) in data[k]}) for i in play.SEEDS]
    metrics={k:dict(wins=wins[k],runs=counts[k],win_rate=wins[k]/counts[k],
                    mean_floor=sum(r['floor'] for r in scored[k])/counts[k]) for k in plan}
    hashes={k:play.read_json(out/k/'manifest.json')['sha256'] for k in plan}
    with play.locked(out/'.summary.lock'):
        play.expand_play.require_manifest(out/'paired-rows.json',paired)
        play.expand_play.require_manifest(out/'summary.json',dict(
            arms=metrics,checkpoints_sha256=hashes,excluded=exclusion,
            pairs=len(paired),scored_pairs=499,scored_by_arm={k:counts[k] for k in plan},
            paired_rows_sha256=sha256(out/'paired-rows.json')))
    tmp=root/'.paired.tmp'
    tmp.write_text(json.dumps(report,indent=2)+'\n')
    tmp.replace(root/'paired.json')

if __name__=='__main__':
    main()
