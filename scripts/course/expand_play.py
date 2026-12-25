"""Prespecified paired SpireHost evaluation of four R2-derived fixed checkpoints."""
import argparse
import fcntl
import json
from contextlib import closing
from pathlib import Path
from time import monotonic

from counterspire.distill import parallel, runtime, vector
from counterspire.distill.mentor_stats import summarize as paired_stats
from scripts.distill import cf_audit

SEEDS = list(range(820001, 820129))
ARMS = ('R2', 'U', 'S', 'G')
R2_SHA = 'fbf6fe38f61742b3d92b41d3aa26b1cba5a3fc3e480b6a314c0537eee9536904'
PINNED = {
    'student_sha256': R2_SHA,
    'teacher_sha256': 'c8a7ca1c4192d51245db76fada53df00b3df8d19988e36d21cc34904939ceae0',
    'game': 'v0.115.0', 'game_sha256': '395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0',
    'vocab_hash': -730061003, 'catalog_hash': 435026937,
    'reset_flags': 134216475, 'teacher_reset_flags': 134216475,
    'removal_ratings_sha256': 'a47bc5b669c901debc93657263d39aac5c485830083291c34dce1f64d7658cd6',
    'commit': '192d5c650e8156481db515c67fc5fa182e6c7a13',
}


def require_manifest(path, expected):
    if path.exists():
        if json.loads(path.read_bytes()) != expected:
            raise ValueError(f'changed manifest: {path}')
    else:
        parallel.write_manifest(path, expected)


def validate_rows(rows, seeds):
    if set(rows) != set(map(str, seeds)):
        raise ValueError('incomplete or unexpected seed panel')
    for seed, row in rows.items():
        if row['seed'] != seed or type(row['win']) is not bool:
            raise ValueError(f'invalid terminal outcome {seed}')
        if type(row['floor']) is not int or row['floor'] < 0:
            raise ValueError(f'invalid terminal floor {seed}')
        if row.get('cap_timeout') is not False:
            raise ValueError(f'non-terminal run {seed}, do not omit')


def evaluate(workspace, out, arm, checkpoint, width):
    import torch
    from counterspire.distill import stages
    out.mkdir(parents=True, exist_ok=True)
    arm_dir = out / arm
    arm_dir.mkdir(exist_ok=True)
    settings = cf_audit.setup(workspace)
    parameter_hash = runtime.sha256(checkpoint)
    if arm == 'R2' and parameter_hash != R2_SHA:
        raise ValueError('R2 checkpoint changed')
    if runtime.sha256(settings['student']) != R2_SHA:
        raise ValueError('runtime student changed')
    with closing(cf_audit.prior.load_runtime(settings, 'cuda:0', arm_dir)) as rt:
        if any(rt.provenance.get(k) != v for k, v in PINNED.items()):
            raise ValueError(f'runtime provenance drift {rt.provenance}')
        if rt.character != 'IRONCLAD' or rt.ascension != 10 or not rt.same_observation:
            raise ValueError('runtime character/ascension/observation changed')
        if arm == 'R2':
            policy = rt.student
        else:
            blob = torch.load(checkpoint, map_location='cpu', weights_only=True)
            for key in ('tokenizer', 'vocab_hash', 'catalog_hash', 'game_version', 'model_config'):
                if blob['extra'][key] != rt.student_extra[key]:
                    raise ValueError(f'{arm} checkpoint metadata changed: {key}')
            policy = rt.load_arm(checkpoint)
            del blob
        policy.net.eval()
        if sum(p.numel() for p in policy.net.parameters()) != 4_029_820:
            raise ValueError('unexpected policy size')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        groups = list(vector.groups(SEEDS, width).values())
        source = {Path(m.__file__).name: runtime.sha256(m.__file__)
                  for m in (runtime, stages, vector, cf_audit)}
        source[Path(__file__).name] = runtime.sha256(__file__)
        common = {
            'provenance': rt.provenance, 'backend': 'SpireHost', 'character': 'IRONCLAD', 'ascension': 10,
            'seeds': SEEDS, 'groups': groups, 'width': width, 'limit': 10000,
            'policy': 'FP32 greedy, CUDA graph with scalar recomputation of near ties',
            'native_tokenizer': bool(rt.student.tokenizer.native), 'source_sha256': source,
            'host_dll_sha256': {p.name: runtime.sha256(p) for p in sorted(Path(rt.host_config.command[1]).parent.glob('*.dll'))},
        }
        require_manifest(out / 'manifest.json', common)
        arm_manifest = {'arm': arm, 'checkpoint': str(checkpoint), 'sha256': parameter_hash}
        require_manifest(arm_dir / 'manifest.json', arm_manifest)
        print('verified', arm_manifest, common, flush=True)
        with vector.lanes(rt, width, arm_dir) as workers:
            for seeds in groups:
                path = arm_dir / f'{seeds[0]}.json'
                if path.exists():
                    validate_rows(json.loads(path.read_bytes()), seeds)
                    continue
                then = monotonic()
                rows = vector.rollout(workers, seeds, policy, limit=10000, replay=vector.Replay())
                validate_rows(rows, seeds)
                parallel.write_manifest(path, rows)
                print('complete', arm, seeds[0], len(seeds), sum(r['win'] for r in rows.values()),
                      round(monotonic() - then, 1), flush=True)
        if runtime.sha256(checkpoint) != parameter_hash:
            raise ValueError('checkpoint changed during evaluation')
    with (out / '.summary.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        summarize(out, allow_incomplete=True)


def summarize(out, allow_incomplete=False):
    common = json.loads((out / 'manifest.json').read_bytes())
    if common['seeds'] != SEEDS:
        raise ValueError('wrong panel')
    results, hashes = {}, {}
    for arm in ARMS:
        arm_dir = out / arm
        paths = [arm_dir / f'{seeds[0]}.json' for seeds in common['groups']]
        if not all(p.exists() for p in paths):
            if allow_incomplete:
                continue
            raise ValueError(f'incomplete arm {arm}')
        rows = {}
        for path, seeds in zip(paths, common['groups'], strict=True):
            part = json.loads(path.read_bytes())
            validate_rows(part, seeds)
            rows.update(part)
        validate_rows(rows, SEEDS)
        results[arm] = rows
        hashes[arm] = json.loads((arm_dir / 'manifest.json').read_bytes())['sha256']
    if not results:
        return
    metrics = {a: {'wins': sum(r['win'] for r in rows.values()), 'runs': len(rows),
                   'win_rate': sum(r['win'] for r in rows.values()) / len(rows),
                   'mean_floor': sum(r['floor'] for r in rows.values()) / len(rows)}
               for a, rows in results.items()}
    report = {'completed_arms': list(results), 'checkpoints_sha256': hashes, 'arms': metrics}
    if set(results) == set(ARMS):
        rows = [{'seed': s, 'arms': {a: dict(results[a][str(s)], game_floor=results[a][str(s)]['floor'])
                                     for a in ARMS}} for s in SEEDS]
        comparisons = [('U', 'R2'), ('S', 'R2'), ('G', 'R2'), ('S', 'U'), ('G', 'U'), ('S', 'G')]
        contrasts = {}
        from counterspire.stage2 import _holm
        for a, b in comparisons:
            pair = [{'seed': row['seed'], 'arms': {k: row['arms'][k] for k in (a, b)}} for row in rows]
            contrasts[f'{a}-{b}'] = paired_stats(pair, a, [b])['paired'][b]
        adjusted = _holm({k: v['mcnemar_exact_two_sided_p'] for k, v in contrasts.items()})
        for k, p in adjusted.items():
            contrasts[k]['holm_adjusted_p'] = p
        report['paired'] = contrasts
        report['panel'] = SEEDS
        report['inference'] = 'Fixed checkpoints, paired whole-seed bootstrap 95% pointwise intervals and exact two-sided McNemar tests Holm-adjusted over all six comparisons. Training variation not estimated.'
        parallel.write_manifest(out / 'paired-rows.json', rows)
    parallel.write_manifest(out / 'summary.json', report)
    print('summary', json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--width', type=int, default=32)
    args = parser.parse_args()
    if args.arm:
        if not args.checkpoint:
            parser.error('--arm requires --checkpoint')
        if not 1 <= args.width <= 64:
            parser.error('width must be 1–64')
        evaluate(args.workspace.resolve(), args.out.resolve(), args.arm, args.checkpoint.resolve(), args.width)
    else:
        summarize(args.out.resolve())


if __name__ == '__main__':
    main()
