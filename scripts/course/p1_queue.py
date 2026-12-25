"""R4 own-policy fine-tuning and matched, conditional evaluation."""
import os
from pathlib import Path
import time
from scripts.course import r4_queue as q, r4_extend as ext, next_play as p
from scripts.course.tune_report import pair, holm

SHA = 'e530446c957fbeeda04dd81d859f2ecd1996ef947058505a591e2f30cb5d27fa'
ARMS = ('R4Signed','R4AllTeacher','R4RandomMatched','R4PositiveOnly')
QUICK = tuple(range(840001,840513,16))
CONFIG = dict(parent_sha256=SHA,updates=256,samples_seen=8192,baseline='R4',
              lr=2e-5,batch_size=32,kl_batch_size=32)


def validate_protocol(old,new):
    a,b = [p.read_json(d/'manifest.json') for d in (old,new)]
    for key in ('provenance','host_dll_sha256','backend','character','ascension',
                'width','limit','policy','native_tokenizer','fresh_lanes_per_group'):
        if a[key]!=b[key]:
            raise ValueError(key)
    for k in set(a['source_sha256'])|set(b['source_sha256']):
        if k not in ('ours_play.py','next_play.py','mille_low.py') and a['source_sha256'].get(k)!=b['source_sha256'].get(k):
            raise ValueError(k)


def reference(root,audit):
    old=root.parent/'course-r4signed-1224'
    first,second=old/'refs/play',old/'extension/play'
    validate_protocol(first,second)
    v=ext.panel(first,'R4',SHA,QUICK,audit)+ext.panel(second,'R4',SHA,ext.STARTS,audit)
    if (len(v),sum(v[:500]),sum(v[:1000]))!=(1008,417,835):
        raise ValueError('reference drift')
    return v


def metrics(data,i,j):
    tests={a:pair(v[i:j],data['R4'][i:j]) for a,v in data.items() if a!='R4'}
    for a,adj in holm({a:t['p'] for a,t in tests.items()}).items():
        tests[a]['holm_p']=adj
    controls={a:pair(data['R4Signed'][i:j],v[i:j]) for a,v in data.items()
              if 'R4Signed' in data and a not in ('R4Signed','R4')}
    return dict(n=j-i,wins={a:sum(v[i:j]) for a,v in data.items()},
                vs_R4=tests,Signed_vs_control=controls)


class Quick(q.Queue):
    def collect(self):
        arms,jobs=super().collect()
        for job in jobs:
            if job.arguments[0]=='r4_fit':
                job.arguments=('p1_fit',*job.arguments[1:])
        return arms,jobs


class Extra(ext.Continuation):
    games_scored_per_arm=488

    def available(self,gpu):
        return not (self.root.parent/'locks'/f'reserve-{gpu}').exists() and super().available(gpu)

    def summarize(self):
        return True  # Both segments are verified together by report() below.


def report(root,queue,selected=()):
    audit={}
    data={'R4':reference(root,audit)}
    validate_protocol(root.parent/'course-r4signed-1224/play',root/'play')
    for a in selected or ARMS:
        _,sha=queue.checkpoint(a)
        v=ext.panel(root/'play',a,sha,QUICK,audit)
        if sum(v[:500])!=p.read_json(root/'play/summary.json')['arms'][a]['wins']:
            raise ValueError(a)
        if selected:
            validate_protocol(root/'play',root/'extension/play')
            v+=ext.panel(root/'extension/play',a,sha,ext.STARTS,audit)
        data[a]=v
    if selected:
        result=dict(first500=metrics(data,0,500),second500=metrics(data,500,1000),
                    pooled1000=metrics(data,0,1000),execution=audit)
        ext.save(root/'extension/paired.json',result)
        q.announce('pooled',result['pooled1000']['wins'])
    else:
        result=dict(**metrics(data,0,500),execution=audit)
        ext.save(root/'paired.json',result)
        q.announce('quick',result['wins'])
        return tuple(a for a in ARMS if result['wins'][a]>417)


def main():
    root=Path(os.environ['NEXT_RUN'])
    w=Path(os.environ['W'])
    lock=q.open_lock(root/'p1.lock')
    if lock is None or 'CUDA_VISIBLE_DEVICES' in os.environ:
        raise SystemExit('busy or masked')
    if q.sha256(w/'runs/sameobs-4m-r4-full/trained/arm-4.pt')!=SHA:
        raise ValueError('wrong R4')
    reference(root,{})
    q.ARMS=ARMS
    ext.save(root/'plan.json',{a:CONFIG for a in ARMS})
    queue=Quick(root,w)
    extra=root/'extension'
    extra.mkdir(exist_ok=True)
    ext.prepare(root,extra)
    q.announce('verified R4 417/500 835/1000; waiting for collect/complete.json')
    while not (root/'collect/complete.json').is_file():
        time.sleep(20)
    if queue.run():
        raise SystemExit('quick stopped')
    selected=report(root,queue)
    ext.save(extra/'decision.json',dict(selected=selected,threshold='wins > 417',baseline='R4'))
    if not selected:
        return
    config={}
    for a in selected:
        path,sha=queue.checkpoint(a)
        link=extra/'train'/a/path.name
        link.parent.mkdir(parents=True,exist_ok=True)
        if not link.exists():
            link.symlink_to(path)
        config[a]=dict(CONFIG,sha256=sha)
    ext.save(extra/'plan.json',config)
    q.ARMS,q.GROUPS=selected,ext.STARTS
    os.environ['NEXT_RUN']=str(extra)
    os.environ['PYTHONPATH']=str(extra/'src')+os.pathsep+os.environ['PYTHONPATH']
    if Extra(extra,w).run():
        raise SystemExit('extension stopped')
    report(root,queue,selected)


if __name__=='__main__':
    main()
