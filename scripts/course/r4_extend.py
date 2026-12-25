"""Detached, evaluation-only continuation of the audited R4 quick panel."""
import json
import os
from pathlib import Path
import shutil
import time

from scripts.course import r4_queue as q, next_play as p
from scripts.course.report_audit import audit_execution
from scripts.course.tune_report import pair, holm

BASE = {'R4USigned':'R4U', 'R4WSigned':'R4', 'R4WEarlySigned':'R4'}
REFS = {'R4U':3, 'R4':4}
STARTS = tuple(range(840513,841009,16))


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2)+'\n')
    tmp.replace(path)


def select(report):
    w = report['wins']
    if report['n'] != 500 or (w['R4U'],w['R4']) != (414,417):
        raise ValueError('unexpected quick panel')
    return {a:b for a,b in BASE.items() if w[a] > w[b]}


def prepare(root, ext):
    # Use a separate evaluator copy so the running quick panel stays frozen.
    src = ext/'src'
    if not src.exists():
        stage = ext/'src.staging'
        shutil.copytree(root/'src',stage,dirs_exist_ok=True)
        f = stage/'scripts/course/next_play.py'
        code = f.read_text()
        if code.count('range(840001, 840513)') != 1:
            raise ValueError('unexpected evaluator')
        f.write_text(code.replace('range(840001, 840513)','range(840513, 841009)')
                     .replace('SEEDS[:500]', 'SEEDS[:488]').replace("'scored_pairs': 500","'scored_pairs': 488")
                     .replace('500-scored / 512-executed','488-scored / 496-executed'))
        stage.rename(src)


def panel(folder, arm, sha, starts, audit):
    manifest = folder/'manifest.json'
    protocol = p.read_json(manifest)
    groups = [list(range(s,s+16)) for s in starts]
    seeds = sum(groups, [])
    if (protocol['groups'] != groups or protocol['seeds'] != seeds or
            protocol['scored_seeds'] != seeds[:488 if starts == STARTS else 500]):
        raise ValueError('seed mismatch')
    d = folder/arm
    ident = p.read_json(d/'manifest.json')
    if ident != {'arm':arm,'sha256':sha}:
        raise ValueError(arm)
    rows = {}
    for group in groups:
        f,r = p.group_files(d,group)
        rows.update(p.read_group(f,r,group,p.group_identity(ident,group,manifest)))
        audit_execution(p.read_json(r),audit)
    return [int(rows[str(s)]['win']) for s in seeds]


class Continuation(q.Queue):
    def checkpoint(self, arm):
        path = self.root/'train'/arm/(arm+'.pt')
        digest = self.plan[arm]['sha256']
        if q.sha256(path) != digest:
            raise ValueError(arm)
        return path,digest

    def summarize(self):
        root = self.root.parent
        decision = p.read_json(self.root/'decision.json')
        prev,cur = [p.read_json(d/'manifest.json') for d in (root/'play',self.play)]
        for key in ('provenance','host_dll_sha256','backend','character','ascension','width',
                    'limit','policy','native_tokenizer','fresh_lanes_per_group'):
            if prev[key] != cur[key]:
                raise ValueError(key)
        audit, data = {}, {}
        for a,c in self.plan.items():
            first = root/('refs/play' if a in REFS else 'play')
            wins = panel(first,a,c['sha256'],range(840001,840513,16),audit)
            wins += panel(self.play,a,c['sha256'],STARTS,audit)
            if len(wins)!=1008 or sum(wins[:500])!=decision['wins'][a]:
                raise ValueError(a)
            data[a] = wins[:1000]
        result = {'execution':audit,'selected':decision['selected']}
        for label,i,j in [('first500',0,500),('second500',500,1000),('pooled1000',0,1000)]:
            tests = {a+' vs '+b:pair(data[a][i:j],data[b][i:j]) for a,b in decision['selected'].items()}
            if label=='second500':
                for k,v in holm({k:t['p'] for k,t in tests.items()}).items():
                    tests[k]['holm_p'] = v
            result[label] = dict(n=j-i,wins={a:sum(v[i:j]) for a,v in data.items()},matched=tests)
        save(self.root/'paired.json',result)
        return True


def main():
    root,plan = p.configure()
    workspace = Path(os.environ['W'])
    ext = root/'extension'
    ext.mkdir(exist_ok=True)
    lock = q.open_lock(ext/'controller.lock')
    if lock is None:
        raise SystemExit('already running')
    if {a:c['baseline'] for a,c in plan.items()} != BASE:
        raise ValueError('baseline mismatch')
    prepare(root,ext)
    refs = {}
    for b,i in REFS.items():
        path = workspace/f'runs/sameobs-4m-r4-full/trained/arm-{i}.pt'
        sha = p.read_json(root/f'refs/arm-{i}.json')['checkpoint_sha256']
        if q.sha256(path)!=sha:
            raise ValueError(b)
        refs[b] = (path,sha)
    q.announce('waiting for audited paired.json', BASE, q.GPUS)
    while not (root/'paired.json').exists():
        if p.read_json(root/'status.json')['stopped']:
            raise SystemExit('quick queue stopped')
        time.sleep(20)
    report = p.read_json(root/'paired.json')
    selected = select(report)
    save(ext/'decision.json',dict(selected=selected,wins=report['wins'],rule='strictly greater',baseline=BASE))
    q.announce('selected',selected)
    if not selected:
        return 0
    configs = {}
    for a in dict.fromkeys([*selected,*selected.values()]):
        if a in refs:
            path,sha = refs[a]
        else:
            path = root/'train'/a/(a+'.pt')
            sha = p.read_json(path.parent/'checkpoint.json')['sha256']
        folder = root/('refs/play' if a in refs else 'play')
        if p.read_json(folder/a/'manifest.json') != dict(arm=a,sha256=sha):
            raise ValueError(a)
        link = ext/'train'/a/(a+'.pt')
        link.parent.mkdir(parents=True,exist_ok=True)
        if not link.exists():
            link.symlink_to(path)
        c = plan[next(k for k,b in BASE.items() if a in (k,b))]
        configs[a] = {k:c[k] for k in ('updates','samples_seen','parent_sha256')}
        configs[a]['sha256'] = sha
    save(ext/'plan.json',configs)
    q.ARMS,q.GROUPS = tuple(configs),STARTS
    os.environ['NEXT_RUN'] = str(ext)
    os.environ['PYTHONPATH'] = str(ext/'src')+os.pathsep+os.environ['PYTHONPATH']
    return Continuation(ext,workspace).run()


if __name__=='__main__':
    raise SystemExit(main())
