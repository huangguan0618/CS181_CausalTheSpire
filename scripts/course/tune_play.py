"""Fixed 16-lane SpireHost evaluation of tuning development and confirmation panels."""
import argparse
import fcntl
import json
from contextlib import closing
from pathlib import Path
from time import monotonic

from counterspire.distill import parallel, runtime, vector
from counterspire.distill.mentor_stats import summarize as paired_stats
from scripts.distill import cf_audit
from scripts.course.expand_play import PINNED, R2_SHA, require_manifest, validate_rows

DEV_ARMS = ('W', 'H', 'T', 'N')
DEV_SEEDS = list(range(820001, 820065))
CONFIRM_SEEDS = list(range(830001, 830129))
S_SHA = '309c727494b20e55b9bd3600b172bcff64d9cea726a17eae4fd4e6462815b88f'
U_SHA = '92fc9791d1671ff571b08444a1b39f2dd55906f7f39d267e92433980af4de107'

def evaluate(workspace, out, arm, checkpoint, seeds, previous):
    width = 16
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
        groups = list(vector.groups(seeds, width).values())
        source = {Path(m.__file__).name: runtime.sha256(m.__file__)
                  for m in (runtime, stages, vector, cf_audit)}
        source[Path(__file__).name] = runtime.sha256(__file__)
        common = {
            'provenance': rt.provenance, 'backend': 'SpireHost', 'character': 'IRONCLAD', 'ascension': 10,
            'seeds': seeds, 'groups': groups, 'width': width, 'limit': 10000,
            'policy': 'FP32 greedy, CUDA graph with scalar recomputation of near ties',
            'native_tokenizer': bool(rt.student.tokenizer.native), 'source_sha256': source,
            'host_dll_sha256': {p.name: runtime.sha256(p) for p in sorted(Path(rt.host_config.command[1]).parent.glob('*.dll'))},
        }
        reference = json.loads((previous / 'manifest.json').read_bytes())
        for field in ('provenance', 'backend', 'character', 'ascension', 'width', 'limit',
                      'policy', 'native_tokenizer', 'host_dll_sha256'):
            if reference[field] != common[field]:
                raise ValueError(f'prior evaluation runtime drift: {field}')
        for name, digest in reference['source_sha256'].items():
            if name != 'expand_play.py' and common['source_sha256'].get(name) != digest:
                raise ValueError(f'prior evaluation source drift: {name}')
        with (out / '.manifest.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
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


def reuse_s(previous, out):
    source = previous / 'S'
    receipt = json.loads((source / 'manifest.json').read_text())
    if receipt['sha256'] != S_SHA:
        raise ValueError('previous S SHA changed')
    dest = out / 'S'
    dest.mkdir(parents=True, exist_ok=True)
    for seeds in vector.groups(DEV_SEEDS, 16).values():
        name = f'{seeds[0]}.json'
        rows = json.loads((source / name).read_bytes())
        validate_rows(rows, seeds)
        require_manifest(dest / name, rows)
    require_manifest(dest / 'manifest.json', receipt)
    require_manifest(dest / 'reuse.json', {'source': str(source),
                     'groups_sha256': {p.name: runtime.sha256(p) for p in sorted(dest.glob('82*.json'))}})


def summarize(out, allow_incomplete=False):
    common = json.loads((out / 'manifest.json').read_bytes())
    seeds = common['seeds']
    dev = seeds == DEV_SEEDS
    if not dev and seeds != CONFIRM_SEEDS:
        raise ValueError('unrecognized panel')
    if dev:
        arms = ('S', *DEV_ARMS)
    else:
        choice = out.parent / 'dev' / 'selection.json'
        winner = json.loads(choice.read_bytes())['selected'] if choice.exists() else None
        arms = ('R2', 'U', 'S', winner, 'F') if winner else ('R2', 'U', 'S', 'F')
    results, hashes = {}, {}
    for arm in arms:
        folder = out / arm
        paths = [folder / f'{group[0]}.json' for group in common['groups']]
        if not all(p.exists() for p in paths):
            if allow_incomplete:
                continue
            raise ValueError(f'incomplete arm {arm}')
        merged = {}
        for path, group in zip(paths, common['groups'], strict=True):
            part = json.loads(path.read_bytes())
            validate_rows(part, group)
            merged.update(part)
        validate_rows(merged, seeds)
        results[arm] = merged
        hashes[arm] = json.loads((folder / 'manifest.json').read_bytes())['sha256']
    if not results:
        return
    metrics = {a: {'wins': sum(v['win'] for v in rows.values()), 'runs': len(rows),
                   'win_rate': sum(v['win'] for v in rows.values()) / len(rows),
                   'mean_floor': sum(v['floor'] for v in rows.values()) / len(rows)}
               for a, rows in results.items()}
    report = {'phase': 'development' if dev else 'confirmation', 'completed_arms': list(results),
              'checkpoints_sha256': hashes, 'arms': metrics}
    if set(results) == set(arms) and (dev or winner is not None):
        rows = [{'seed': s, 'arms': {a: dict(results[a][str(s)], game_floor=results[a][str(s)]['floor'])
                                     for a in arms}} for s in seeds]
        if dev:
            comparisons = [(a, 'S') for a in DEV_ARMS]
        else:
            comparisons = [(a, b) for i, a in enumerate(arms) for b in arms[:i]]
        contrasts = {}
        from counterspire.stage2 import _holm
        for a, b in comparisons:
            pair = [{'seed': row['seed'], 'arms': {k: row['arms'][k] for k in (a, b)}} for row in rows]
            contrasts[f'{a}-{b}'] = paired_stats(pair, a, [b])['paired'][b]
        adjusted = _holm({k: v['mcnemar_exact_two_sided_p'] for k, v in contrasts.items()})
        for k, p in adjusted.items():
            contrasts[k]['holm_adjusted_p'] = p
        report['paired'] = contrasts
        report['panel'] = seeds
        report['inference'] = 'Fixed checkpoints, paired whole-seed bootstrap 95% pointwise intervals; exact McNemar Holm-adjusted over all listed pairwise contrasts. Training variation not estimated.'
        parallel.write_manifest(out / 'paired-rows.json', rows)
        if dev:
            selected = max(DEV_ARMS, key=lambda a: metrics[a]['wins'])
            require_manifest(out / 'selection.json', {'selected': selected,
                             'selected_sha256': hashes[selected],
                             'rule': 'maximize 64-game wins, tie order W,H,T,N',
                             'wins': {a: metrics[a]['wins'] for a in DEV_ARMS}})
    parallel.write_manifest(out / 'summary.json', report)
    print('summary', json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--phase', choices=('dev', 'confirm'), required=True)
    parser.add_argument('--arm', choices=('R2', 'U', 'S', 'W', 'H', 'T', 'N', 'F'), required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--expected-sha', required=True)
    args = parser.parse_args()
    out = args.out.resolve() / args.phase
    checkpoint = args.checkpoint.resolve()
    if runtime.sha256(checkpoint) != args.expected_sha:
        raise ValueError('checkpoint receipt SHA mismatch')
    for arm, digest in (('R2', R2_SHA), ('S', S_SHA), ('U', U_SHA)):
        if args.arm == arm and args.expected_sha != digest:
            raise ValueError(f'prior {arm} SHA changed')
    if args.phase == 'dev':
        if args.arm not in DEV_ARMS:
            raise ValueError('invalid development arm')
        out.mkdir(parents=True, exist_ok=True)
        with (out / '.reuse.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            reuse_s(args.previous.resolve(), out)
    else:
        # Only the preselected P1 winner can enter confirmation.
        if args.arm in DEV_ARMS:
            choice = json.loads((out.parent / 'dev' / 'selection.json').read_bytes())
            if args.arm != choice['selected'] or args.expected_sha != choice['selected_sha256']:
                raise ValueError('P1 finalist does not match development selection')
    evaluate(args.workspace.resolve(), out, args.arm, checkpoint,
             DEV_SEEDS if args.phase == 'dev' else CONFIRM_SEEDS, args.previous.resolve())


if __name__ == '__main__':
    main()
