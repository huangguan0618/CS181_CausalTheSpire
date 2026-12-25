"""Collect fresh R4 trajectories and same-observation teacher-action forks."""

import argparse
from contextlib import closing
import fcntl
import json
from pathlib import Path
import shutil
import tempfile
import time

import torch

from counterspire.distill import fast_audit, runtime, softkl, vector
from scripts.course import branch_replay, mille_low
from scripts.distill import cf_audit
from spire.tokenize import SampleBlock

PARENT = 'e530446c957fbeeda04dd81d859f2ecd1996ef947058505a591e2f30cb5d27fa'
TEACHER = 'c8a7ca1c4192d51245db76fada53df00b3df8d19988e36d21cc34904939ceae0'
HOST = 'f000348fc033ad2cc0962f20c801e9a8e31e399ca8c1c06625723b4fa6ffb603'
START = 961001
TARGET = 960
MAX_REJECTED = 40
NODES = 8
SAMPLE_SEED = 240612
DISK_FLOOR = 8 * 2**30
CHECKPOINT = 'runs/sameobs-4m-r4-full/trained/arm-4.pt'


def save_json(path, record):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as handle:
        json.dump(record, handle, indent=2)
        handle.write('\n')
    Path(handle.name).replace(path)


def manifest():
    return dict(arm='R4', policy='ema', parent_sha256=PARENT, teacher_sha256=TEACHER,
                parent_path=CHECKPOINT, host_dll_sha256=HOST, character='IRONCLAD',
                ascension=10, start_seed=START, target_games=TARGET,
                max_rejected=MAX_REJECTED, nodes_per_game=NODES, sample_seed=SAMPLE_SEED,
                collector_sha=runtime.sha256(__file__))


def initialize(out):
    for name in ('games', 'logs', 'locks', 'rejected'):
        (out/name).mkdir(parents=True, exist_ok=True)
    path = out/'manifest.json'
    if path.exists():
        if json.loads(path.read_bytes()) != manifest():
            raise ValueError('collection manifest mismatch')
    else:
        save_json(path, manifest())


def collect(rt, seed, out, logs, gpu, rank):
    started = time.monotonic()
    rt.student.audit_graph = vector.Replay()
    try:
        nodes, (run,) = fast_audit.collect(rt, [seed], max_nodes_per_seed=NODES,
            max_decisions=10000, sample_seed=SAMPLE_SEED, batch_size=16, control_trace=True)
    finally:
        rt.student.audit_graph = None
        rt.close()
    natural_sec = time.monotonic() - started
    print('natural', seed, run, natural_sec, flush=True)
    if run.get('cap_timeout') or len(nodes) != NODES:
        reason = 'natural_cap' if run.get('cap_timeout') else 'insufficient_disagreements'
        save_json(out/'rejected'/f'{seed}.json', dict(seed=seed, reason=reason, natural=run))
        return

    natural = {}
    for node in nodes:
        node['student_win'] = run['win']
        natural[node['id']] = dict(run, id=node['id'], student_sha256=PARENT,
            provenance=rt.provenance, character=rt.character, ascension=rt.ascension,
            cap_timeout=False)
    samples = {}
    paired = branch_replay.paired_batch(rt, nodes, natural, student_sha=PARENT,
        teacher_sha=TEACHER, out=logs, control=True, verify_scalar=False,
        replay=vector.Replay(), capture=lambda n,s: samples.update({n['id']:s}))
    rows = []
    for node in nodes:
        result = paired[node['id']]
        if result['cap_timeout']:
            save_json(out/'rejected'/f'{seed}.json', dict(seed=seed, reason='intervention_cap',
                      natural=run, intervention=result))
            return
        rows.append(dict(id=node['id'], seed=seed, step=node['step'],
            fingerprint=node['replay_hashes'][-1], student_action=node['student_action'],
            teacher_action=node['teacher_action'], student=dict(run, cap_timeout=False),
            teacher=result))

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        (stage/'rows.json').write_text(json.dumps(rows, indent=2))
        block = SampleBlock.from_samples([samples[node['id']] for node in nodes])
        torch.save(softkl.pack_block(block), stage/'samples.pt')
        receipt = dict(arm='R4', policy='ema', parent_sha256=PARENT, teacher_sha256=TEACHER,
            host_dll_sha256=HOST, provenance=rt.provenance,
            character=rt.character, ascension=rt.ascension,
            rows_sha256=runtime.sha256(stage/'rows.json'),
            samples_sha256=runtime.sha256(stage/'samples.pt'),
            control_verified=True, gpu=gpu, rank=rank, seed=seed, ended=time.time(),
            collector_sha=runtime.sha256(__file__), natural_sec=natural_sec,
            total_sec=time.monotonic()-started, deltas=[row['teacher']['delta'] for row in rows])
        (stage/'receipt.json').write_text(json.dumps(receipt, indent=2))
        stage.rename(out/'games'/str(seed))
    print('commit', seed, receipt['total_sec'], receipt['deltas'], flush=True)


def pending(out):
    rejected = len(list((out/'rejected').glob('*.json')))
    if rejected > MAX_REJECTED:
        raise RuntimeError('rejection budget exceeded')
    return [seed for seed in range(START, START + TARGET + rejected)
            if not (out/'games'/str(seed)).exists()
            and not (out/'rejected'/f'{seed}.json').exists()]


def worker(workspace, out, gpu, rank):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    settings = cf_audit.setup(workspace)
    settings['student'] = workspace/CHECKPOINT
    for key, digest in [('student', PARENT), ('teacher', TEACHER)]:
        if runtime.sha256(settings[key]) != digest:
            raise ValueError(f'{key} checkpoint mismatch')
    host = settings['repo']/'host/out/bin/SpireHost/release/SpireHost.dll'
    if runtime.sha256(host) != HOST:
        raise ValueError('host DLL mismatch')
    logs = out/'logs'/f'{gpu}-{rank}'
    logs.mkdir(exist_ok=True)
    loader = mille_low.patient_loader(cf_audit.prior.load_runtime)
    with closing(loader(settings, 'cuda:0', logs)) as rt:
        if Path(rt.provenance['host_command'][1]).resolve() != host.resolve():
            raise ValueError('runtime uses unexpected host DLL')
        print('identity', gpu, rank, rt.provenance, flush=True)
        while not (out/'PAUSE').exists():
            if shutil.disk_usage(out).free < DISK_FLOOR:
                raise RuntimeError('disk free space below 8 GiB')
            seeds = pending(out)
            if not seeds:
                return
            for seed in seeds:
                with (out/'locks'/f'{seed}.lock').open('a') as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if ((out/'games'/str(seed)).exists() or
                            (out/'rejected'/f'{seed}.json').exists()):
                        continue
                    print('start', seed, gpu, rank, flush=True)
                    collect(rt, seed, out, logs, gpu, rank)
                    break
            else:
                time.sleep(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workspace', type=Path)
    parser.add_argument('--gpu', type=int, choices=range(4))
    parser.add_argument('--rank', type=int)
    args = parser.parse_args()
    if args.gpu is None:
        initialize(args.out)
    else:
        if json.loads((args.out/'manifest.json').read_bytes()) != manifest():
            raise ValueError('collection manifest mismatch')
        worker(args.workspace, args.out, args.gpu, args.rank)


if __name__ == '__main__':
    main()
