"""Small prespecified uniform disagreement sample. No score or outcome selection."""
from pathlib import Path
from contextlib import closing
import json, time, tempfile, os, sys
import torch
from spire.tokenize import SampleBlock
from counterspire.distill import runtime, vector, fast_audit, softkl
from scripts.course import branch_replay, mille_low
from scripts.course.r3_pilot import TEACHER_SHA, R3_SHA
from scripts.distill import cf_audit

PARENT = 'cb31ef1839901bc71987817deb64de120cd0734cee2d01eca8f9156bda507c7b'
W = Path(os.environ['W'])
ROOT = Path(os.environ['NEXT_RUN'])
GPU = int(sys.argv[1])
if GPU not in (0,1,2):
    raise ValueError('reserved device')
ARM = 'R3' if GPU==2 else 'ScratchU'
if GPU==2:
    PARENT = R3_SHA
OUT = ROOT/ARM
SEEDS = range(951001,951241) if GPU==2 else range(941001+GPU,941241,2)
PILOT = len(sys.argv)>2 and sys.argv[2]=='pilot'
WORKERS = 1 if PILOT else (4 if GPU==2 else 2)
RANK = int(os.environ.get('BRANCH_RANK','0'))
if not 0 <= RANK < WORKERS:
    raise ValueError('worker rank')
SEEDS = SEEDS[RANK::WORKERS]
if PILOT:
    assert GPU == 0
    OUT = ROOT/'local-pilot'
    SEEDS = range(940001,940009)


def collect(rt, seed, logs):
    start = time.monotonic()
    rt.student.audit_graph = vector.Replay()
    nodes,(run,) = fast_audit.collect(rt,[seed],max_nodes_per_seed=4 if PILOT else 8,max_decisions=10000,
                                     sample_seed=240612,batch_size=16,control_trace=True)
    rt.student.audit_graph = None
    rt.close()
    natural_sec = time.monotonic()-start
    print('natural',seed,run,natural_sec,flush=True)
    if len(nodes) != (4 if PILOT else 8) or run.get('cap_timeout'):
        raise ValueError('no usable disagreements or incomplete run')
    natural = {}
    for n in nodes:
        n['student_win'] = run['win']
        natural[n['id']] = dict(run,id=n['id'],student_sha256=PARENT,provenance=rt.provenance,
                                character=rt.character,ascension=rt.ascension,cap_timeout=False)
    samples = {}
    result = branch_replay.paired_batch(rt,nodes,natural,student_sha=PARENT,teacher_sha=TEACHER_SHA,
        out=logs,control=True,verify_scalar=False,replay=vector.Replay(),
        capture=lambda n,s: samples.update({n['id']:s}))
    rows = []
    for n in nodes:
        r = result[n['id']]
        if r['cap_timeout']:
            raise ValueError('incomplete intervention')
        rows.append(dict(id=n['id'],seed=seed,step=n['step'],fingerprint=n['replay_hashes'][-1],
                         student_action=n['student_action'],teacher_action=n['teacher_action'],
                         student=dict(run,cap_timeout=False),teacher=r))
    games = OUT/'games'
    games.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        d = Path(tmp)
        (d/'rows.json').write_text(json.dumps(rows,indent=2))
        block = SampleBlock.from_samples([samples[n['id']] for n in nodes])
        torch.save(softkl.pack_block(block),d/'samples.pt')
        receipt = dict(parent_sha256=PARENT,teacher_sha256=TEACHER_SHA,provenance=rt.provenance,
                       rows_sha256=runtime.sha256(d/'rows.json'),samples_sha256=runtime.sha256(d/'samples.pt'),
                       control_verified=True,arm=ARM,gpu=GPU,rank=RANK,seed=seed,ended=time.time(),collector_sha=runtime.sha256(__file__),natural_sec=natural_sec,total_sec=time.monotonic()-start,
                       deltas=[r['teacher']['delta'] for r in rows])
        (d/'receipt.json').write_text(json.dumps(receipt,indent=2))
        d.rename(games/str(seed))
    print('commit',seed,receipt['total_sec'],receipt['deltas'],flush=True)


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    logs = OUT/'logs'/str(GPU)/str(RANK)
    logs.mkdir(parents=True,exist_ok=True)
    settings = cf_audit.setup(W)
    settings['student'] = W/('runs/sameobs-4m-r3-full/trained/arm-4.pt' if GPU==2 else 'runs/course-next-20261223/train/ScratchU/ScratchU.pt')
    for key,digest in [('student',PARENT),('teacher',TEACHER_SHA)]:
        if runtime.sha256(settings[key]) != digest:
            raise ValueError('checkpoint mismatch')
    with closing(mille_low.patient_loader(cf_audit.prior.load_runtime)(settings,'cuda:0',logs)) as rt:
        print('identity',ARM,PARENT,GPU,os.environ.get('CUDA_VISIBLE_DEVICES'),flush=True)
        for seed in SEEDS:
            if (ROOT/'PAUSE').exists(): return
            if not (OUT/'games'/str(seed)).exists():
                collect(rt,seed,logs)


if __name__=='__main__':
    main()
