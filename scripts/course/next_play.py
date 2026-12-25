"""Run the fixed 500-scored / 512-executed seed Ironclad A10 panel with restartable 16-lane groups."""

import argparse
from contextlib import ExitStack, closing, contextmanager
from copy import deepcopy
import fcntl
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
from time import monotonic

from counterspire.distill import parallel, runtime, stages, vector
from scripts.course import expand_play, tune_play, mille_play, mille_low
from scripts.distill import cf_audit

ARMS = ()  # Loaded from NEXT_RUN/plan.json before evaluation.
BASELINE_SHA = {'R2': expand_play.R2_SHA, 'U': tune_play.U_SHA, 'S': tune_play.S_SHA}
SEEDS = list(range(840001, 840513))
WIDTH = 16
LIMIT = 10_000
GROUPS = list(vector.groups(SEEDS, WIDTH).values())
PANEL = {
    'arms': list(ARMS), 'seeds': SEEDS, 'groups': GROUPS,
    'width': WIDTH, 'limit': LIMIT, 'fresh_lanes_per_group': True,
    'scored_seeds': SEEDS[:500],
}
POLICY = 'FP32 greedy, CUDA graph with scalar recomputation of near ties'


@contextmanager
def locked(path, *, wait=True):
    with path.open('a') as stream:
        flags = fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB
        try:
            fcntl.flock(stream, flags)
        except BlockingIOError:
            yield False
        else:
            yield True


def configure():
    """Load the immutable run plan without requiring it merely to import helpers."""
    global ARMS
    value = os.environ.get('NEXT_RUN', '')
    root = Path(value)
    if not value or not root.is_absolute():
        raise ValueError('NEXT_RUN must name an absolute run directory')
    plan = read_json(root / 'plan.json')
    if not isinstance(plan, dict) or not plan:
        raise ValueError('plan.json must map arm names to training configurations')
    if any(not isinstance(a, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', a)
           or not isinstance(config, dict) for a, config in plan.items()):
        raise ValueError('invalid arm name or configuration in plan.json')
    ARMS = tuple(plan)
    PANEL['arms'] = list(ARMS)
    return root.resolve(), plan


def validate_checkpoint_sha(arm, digest):
    if not isinstance(digest, str) or not re.fullmatch(r'[a-f0-9]{64}', digest):
        raise ValueError(f'invalid SHA-256 for {arm}')
    if arm in BASELINE_SHA and digest != BASELINE_SHA[arm]:
        raise ValueError(f'pinned baseline SHA-256 mismatch for {arm}')


def read_json(path):
    return json.loads(path.read_bytes())


def comparable_provenance(provenance):
    command = provenance['host_command']
    # The prior receipt has the absolute cluster path. The exact DLLs are compared separately.
    return dict(provenance, host_command=[command[0], Path(command[1]).name, *command[2:]])


def common_manifest(rt, reference):
    provenance = comparable_provenance(rt.provenance)
    if any(provenance.get(k) != v for k, v in expand_play.PINNED.items()):
        raise ValueError('pinned runtime provenance drift')
    if rt.character != 'IRONCLAD' or rt.ascension != 10 or not rt.same_observation:
        raise ValueError('runtime character, ascension or observation mode changed')
    modules = (runtime, stages, vector, cf_audit, expand_play, tune_play, mille_play, mille_low)
    sources = {Path(m.__file__).name: runtime.sha256(m.__file__) for m in modules}
    sources[Path(__file__).name] = runtime.sha256(__file__)
    host_dir = Path(rt.host_config.command[1]).parent
    common = {
        **PANEL, 'provenance': provenance, 'backend': 'SpireHost',
        'character': rt.character, 'ascension': rt.ascension, 'policy': POLICY,
        'native_tokenizer': bool(rt.student.tokenizer.native), 'source_sha256': sources,
        'host_dll_sha256': {p.name: runtime.sha256(p) for p in sorted(host_dir.glob('*.dll'))},
    }
    previous = dict(reference, provenance=comparable_provenance(reference['provenance']))
    for field in ('provenance', 'backend', 'character', 'ascension', 'width', 'limit',
                  'policy', 'native_tokenizer', 'host_dll_sha256'):
        if common[field] != previous[field]:
            raise ValueError(f'prior evaluation runtime drift: {field}')
    for name, digest in previous['source_sha256'].items():
        if sources.get(name) != digest:
            raise ValueError(f'prior evaluation source drift: {name}')
    return common


def load_policy(rt, arm, checkpoint, digest):
    import torch

    if arm == 'R2':
        policy = rt.student
    else:
        payload = checkpoint.read_bytes()
        if sha256(payload).hexdigest() != digest:
            raise ValueError(f'checkpoint changed before load: {arm}')
        blob = torch.load(BytesIO(payload), map_location='cpu', weights_only=True)
        for key in ('tokenizer', 'vocab_hash', 'catalog_hash', 'game_version', 'model_config'):
            if blob['extra'][key] != rt.student_extra[key]:
                raise ValueError(f'{arm} checkpoint metadata changed: {key}')
        net = deepcopy(rt.student.net)
        net.load_state_dict(blob['ema'])
        policy = rt.with_net(net)
    policy.net.eval()
    if sum(p.numel() for p in policy.net.parameters()) != 4_029_820:
        raise ValueError('unexpected policy size')
    if any(p.dtype != torch.float32 for p in policy.net.parameters()):
        raise ValueError('expected FP32 policy')
    return policy


def group_files(arm_dir, seeds):
    first = seeds[0]
    return arm_dir / f'{first}.json', arm_dir / f'{first}.receipt.json'


def group_identity(arm_receipt, seeds, common):
    return {**arm_receipt, 'seeds': seeds, 'manifest_sha256': runtime.sha256(common)}


def read_group(path, receipt_path, seeds, identity):
    payload = path.read_bytes()
    receipt = read_json(receipt_path)
    expected = dict(identity, rows_sha256=sha256(payload).hexdigest())
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError(f'group receipt mismatch: {path}')
    rows = json.loads(payload)
    expand_play.validate_rows(rows, seeds)
    return rows


def evaluate(args):
    root, plan = configure()
    if args.arm not in plan:
        raise ValueError('arm is not in NEXT_RUN/plan.json')
    if args.out.resolve() != root / 'play':
        raise ValueError('--out must be NEXT_RUN/play')
    arm, digest = args.arm, args.expected_sha
    out, checkpoint = args.out.resolve(), args.checkpoint.resolve()
    validate_checkpoint_sha(arm, digest)
    if runtime.sha256(checkpoint) != digest:
        raise ValueError(f'checkpoint receipt SHA mismatch: {arm}')
    reference = read_json(args.previous / 'manifest.json')
    if reference['seeds'] != tune_play.CONFIRM_SEEDS:
        raise ValueError('--previous must point to the tuning confirmation directory')
    arm_dir = out / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    arm_receipt = {'arm': arm, 'sha256': digest}
    with locked(arm_dir / '.manifest.lock'):
        expand_play.require_manifest(arm_dir / 'manifest.json', arm_receipt)

    jobs = GROUPS[args.shard_index::args.shard_count]
    manifest = out / 'manifest.json'
    rt = None
    completed = reused = busy = 0
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    with ExitStack() as resources:
        for seeds in jobs:
            path, receipt_path = group_files(arm_dir, seeds)
            with locked(path.with_suffix('.lock'), wait=False) as acquired:
                if not acquired:
                    busy += 1
                    continue
                if path.exists():
                    read_group(path, receipt_path, seeds, group_identity(arm_receipt, seeds, manifest))
                    reused += 1
                    continue
                if rt is None:
                    import torch

                    settings = cf_audit.setup(args.workspace.resolve())
                    if runtime.sha256(settings['student']) != BASELINE_SHA['R2']:
                        raise ValueError('runtime student checkpoint changed')
                    rt = resources.enter_context(closing(
                        cf_audit.prior.load_runtime(settings, args.device, arm_dir)))
                    common = common_manifest(rt, reference)
                    with locked(out / '.manifest.lock'):
                        expand_play.require_manifest(manifest, common)
                    torch.backends.cuda.matmul.allow_tf32 = False
                    torch.backends.cudnn.allow_tf32 = False
                    policy = load_policy(rt, arm, checkpoint, digest)
                    execution = {
                        'checkpoint': str(checkpoint), 'host_command': list(rt.host_config.command),
                        'device': args.device, 'gpu': torch.cuda.get_device_name(args.device),
                        'compute_capability': list(torch.cuda.get_device_capability(args.device)),
                        'torch_version': str(torch.__version__), 'cuda_version': torch.version.cuda,
                        'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG'],
                    }
                then = monotonic()
                logs = arm_dir / 'logs' / str(seeds[0])
                logs.mkdir(parents=True, exist_ok=True)
                with vector.lanes(rt, WIDTH, logs) as workers:
                    rows = vector.rollout(workers, seeds, policy, limit=LIMIT, replay=vector.Replay())
                expand_play.validate_rows(rows, seeds)
                if runtime.sha256(checkpoint) != digest:
                    raise ValueError(f'checkpoint changed during evaluation: {arm}')
                identity = group_identity(arm_receipt, seeds, manifest)
                # The atomic raw file rename is the commit. A receipt by itself is retryable.
                row_digest = sha256(parallel.encode(rows) + b'\n').hexdigest()
                parallel.write_manifest(receipt_path, dict(identity, rows_sha256=row_digest, **execution))
                parallel.write_manifest(path, rows)
                completed += 1
                print('complete', arm, seeds[0], len(seeds), sum(r['win'] for r in rows.values()),
                      round(monotonic() - then, 1), flush=True)
    print(f'{arm} groups completed={completed} reused={reused} busy={busy}', flush=True)


def summarize(out):
    configure()
    manifest = out / 'manifest.json'
    common = read_json(manifest)
    if any(common.get(key) != value for key, value in PANEL.items()):
        raise ValueError('invalid evaluation panel manifest')
    results, hashes = {}, {}
    for arm in ARMS:
        arm_dir = out / arm
        if not (arm_dir / 'manifest.json').is_file():
            raise ValueError(f'incomplete panel: missing arm {arm}')
        arm_receipt = read_json(arm_dir / 'manifest.json')
        if arm_receipt['arm'] != arm or set(arm_receipt) != {'arm', 'sha256'}:
            raise ValueError(f'invalid arm receipt: {arm}')
        validate_checkpoint_sha(arm, arm_receipt['sha256'])
        results[arm] = {}
        hashes[arm] = arm_receipt['sha256']
        for seeds in GROUPS:
            path, receipt_path = group_files(arm_dir, seeds)
            if not path.is_file():
                raise ValueError(f'incomplete panel: {arm} starts at seed {seeds[0]}')
            identity = group_identity(arm_receipt, seeds, manifest)
            results[arm].update(read_group(path, receipt_path, seeds, identity))
        expand_play.validate_rows(results[arm], SEEDS)
    paired = [{'seed': seed,
               'arms': {arm: dict(results[arm][str(seed)], game_floor=results[arm][str(seed)]['floor'])
                        for arm in ARMS}}
              for seed in SEEDS]
    metrics = {}
    for arm, rows in results.items():
        rows = {str(seed): rows[str(seed)] for seed in SEEDS[:500]}
        wins = sum(row['win'] for row in rows.values())
        metrics[arm] = {
            'runs': len(rows), 'wins': wins, 'win_rate': wins / len(rows),
            'mean_floor': sum(row['floor'] for row in rows.values()) / len(rows),
        }
    with locked(out / '.summary.lock'):
        expand_play.require_manifest(out / 'paired-rows.json', paired)
        expand_play.require_manifest(out / 'summary.json', {
            'checkpoints_sha256': hashes, 'arms': metrics, 'pairs': len(paired), 'scored_pairs': 500,
            'paired_rows_sha256': runtime.sha256(out / 'paired-rows.json'),
        })
    print(json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('run', help='evaluate one fixed checkpoint')
    run.add_argument('--workspace', type=Path, required=True)
    run.add_argument('--out', type=Path, required=True)
    run.add_argument('--previous', type=Path, required=True, help='prior tuning play/confirm directory')
    run.add_argument('--arm', required=True)
    run.add_argument('--checkpoint', type=Path, required=True)
    run.add_argument('--expected-sha', required=True)
    run.add_argument('--device', default='cuda:0')
    run.add_argument('--shard-count', type=int, default=1)
    run.add_argument('--shard-index', type=int, default=0)
    summary = commands.add_parser('summarize', help='validate and publish the complete paired panel')
    summary.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'summarize':
        summarize(args.out.resolve())
        return
    if not 0 <= args.shard_index < args.shard_count <= len(GROUPS):
        run.error('expected 0 <= shard-index < shard-count <= 32')
    if not re.fullmatch(r'cuda:[0-9]+', args.device):
        run.error('--device must be cuda:<index>')
    cf_audit.prior.load_runtime = mille_low.patient_loader(cf_audit.prior.load_runtime)
    evaluate(args)


if __name__ == '__main__':
    main()
