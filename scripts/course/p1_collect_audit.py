"""Audit committed P1 game pairs and write the completion certificate."""

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
from pathlib import Path
import tempfile

from scripts.course.check_causal import (
    check_samples, common_provenance, is_hash, is_int, read_json, require, sha256, terminal,
)

PARENT = 'e530446c957fbeeda04dd81d859f2ecd1996ef947058505a591e2f30cb5d27fa'
TEACHER = 'c8a7ca1c4192d51245db76fada53df00b3df8d19988e36d21cc34904939ceae0'
HOST = 'f000348fc033ad2cc0962f20c801e9a8e31e399ca8c1c06625723b4fa6ffb603'
COLLECTOR = '713b865b41dae6bc0401ac3ea2c5150a2a2943180ab57de16675bc83bf4e3a6e'
CHECKPOINT = 'runs/sameobs-4m-r4-full/trained/arm-4.pt'
START, TARGET, MAX_REJECTED, NODES = 961001, 960, 40, 8
IDENTITY = dict(arm='R4', policy='ema', parent_sha256=PARENT, teacher_sha256=TEACHER,
                host_dll_sha256=HOST, character='IRONCLAD', ascension=10, collector_sha=COLLECTOR)
MANIFEST = dict(IDENTITY, parent_path=CHECKPOINT, start_seed=START, target_games=TARGET,
                max_rejected=MAX_REJECTED, nodes_per_game=NODES, sample_seed=240612)
PROVENANCE = {
    'commit': '192d5c650e8156481db515c67fc5fa182e6c7a13',
    'vocab_hash': -730061003,
    'catalog_hash': 435026937,
    'reset_flags': 134216475,
    'teacher_reset_flags': 134216475,
    'removal_ratings_sha256': 'a47bc5b669c901debc93657263d39aac5c485830083291c34dce1f64d7658cd6',
    'host_command': ['dotnet', 'SpireHost.dll', '--serve'],
}


def check_game(directory, seed):
    """Verify one atomic commit and return its provenance, node IDs and outcomes."""
    receipt_path = directory/'receipt.json'
    receipt = read_json(receipt_path)
    require(all(receipt.get(k) == v for k, v in IDENTITY.items()), 'collection receipt identity mismatch')
    require(is_int(receipt['seed']) and receipt['seed'] == seed, 'receipt seed mismatch')
    require(is_int(receipt['gpu'], 0, 3) and is_int(receipt['rank'], 0, 15), 'invalid worker receipt')
    require(receipt['control_verified'] is True, 'missing replicated student control')
    provenance = common_provenance(receipt['provenance'], PARENT)
    require(all(provenance.get(k) == v for k, v in PROVENANCE.items()), 'runtime provenance mismatch')
    require(all(type(receipt[k]) in (int, float) and math.isfinite(receipt[k])
                for k in ('natural_sec', 'total_sec', 'ended'))
            and 0 < receipt['natural_sec'] <= receipt['total_sec'], 'invalid collection times')

    rows_path, samples_path = directory/'rows.json', directory/'samples.pt'
    for field, path in [('rows_sha256', rows_path), ('samples_sha256', samples_path)]:
        require(sha256(path) == receipt[field], f'{path.name} hash mismatch')
    rows = read_json(rows_path)
    require(type(rows) is list and len(rows) == NODES, 'wrong node count')
    natural = rows[0]['student']
    terminal(natural, seed)
    require(all(is_hash(natural[k]) for k in ('action_hash', 'terminal_hash')), 'missing natural hashes')
    require(is_int(natural['trainable_disagreements'], NODES, natural['decisions']),
            'invalid natural disagreement count')
    seen, steps, deltas, transitions = set(), [], [], Counter()
    for row in rows:
        node, step, alt = row['id'], row['step'], row['teacher']
        require(is_hash(node) and node not in seen, 'invalid or duplicate node ID')
        require(is_int(row['seed']) and row['seed'] == seed and row['student'] == natural,
                'wrong natural branch')
        require(is_int(step, 0, natural['decisions'] - 1), 'invalid decision number')
        require(all(is_hash(v) for v in (row['fingerprint'], alt['fingerprint'])),
                'invalid observation or terminal fingerprint')
        require(all(is_int(row[k]) for k in ('student_action', 'teacher_action'))
                and row['student_action'] != row['teacher_action'], 'invalid paired actions')
        terminal(alt, seed)
        require(alt['id'] == node and alt['step'] == step and alt['action'] == row['teacher_action']
                and alt['student_action'] == row['student_action']
                and all(is_int(alt[k]) for k in ('step', 'action', 'student_action')),
                'teacher branch refers to the wrong node or actions')
        require(alt['student_sha256'] == PARENT and alt['teacher_sha256'] == TEACHER,
                'wrong intervention policies')
        require(alt['natural_win'] is natural['win'], 'wrong natural outcome on intervention')
        delta = int(alt['win']) - int(natural['win'])
        require(type(alt['delta']) is int and alt['delta'] == delta, 'incorrect paired delta')
        seen.add(node)
        steps.append(step)
        deltas.append(delta)
        transitions[(natural['win'], alt['win'])] += 1
    require(steps == sorted(set(steps)), 'decision steps are duplicated or out of order')
    require(receipt['deltas'] == deltas and all(type(d) is int for d in receipt['deltas']),
            'receipt deltas differ from paired outcomes')
    check_samples(samples_path, rows)
    return provenance, seen, natural['win'], transitions, sha256(receipt_path)


def check_rejection(path, seed):
    record = read_json(path)
    natural, reason = record['natural'], record['reason']
    require(record['seed'] == seed and natural['seed'] == str(seed), 'wrong rejected seed')
    if reason == 'natural_cap':
        require(natural['cap_timeout'] is True, 'missing natural cap')
    elif reason == 'insufficient_disagreements':
        terminal({'cap_timeout': False, **natural}, seed)
        require(is_int(natural['trainable_disagreements'], 0, NODES - 1), 'enough disagreements')
    elif reason == 'intervention_cap':
        terminal({'cap_timeout': False, **natural}, seed)
        branch = record['intervention']
        require(branch['seed'] == str(seed) and branch['cap_timeout'] is True
                and branch['win'] is None and branch['cap'] in ('host', 'suffix'), 'missing intervention cap')
    else:
        raise ValueError(f'unknown rejection reason {reason}')


def audit(root, allow_incomplete=False, *, workspace=None):
    root = Path(root)
    require(read_json(root/'manifest.json') == MANIFEST, 'unexpected collection manifest')
    source = root/'src/scripts/course/p1_collect.py'
    if source.exists():
        require(sha256(source) == COLLECTOR, 'collector source hash mismatch')
    if workspace is not None:
        workspace = Path(workspace)
        historical = workspace/'runs/course-r4signed-1224/refs/arm-4.json'
        require(read_json(historical)['checkpoint_sha256'] == PARENT
                and sha256(workspace/CHECKPOINT) == PARENT, 'historical R4 source mismatch')
        require(sha256(workspace/'spirenet-v01150/host/out/bin/SpireHost/release/SpireHost.dll') == HOST,
                'current host DLL mismatch')

    games = sorted(int(path.name) for path in (root/'games').iterdir() if path.is_dir())
    rejected = sorted(int(path.stem) for path in (root/'rejected').glob('*.json'))
    expected = set(range(START, START + TARGET + len(rejected)))
    require(len(rejected) <= MAX_REJECTED and not set(games).intersection(rejected)
            and set(games + rejected) <= expected, 'unexpected collection seeds')
    for seed in rejected:
        check_rejection(root/'rejected'/f'{seed}.json', seed)
    complete = set(games + rejected) == expected and len(games) == TARGET
    require(complete or allow_incomplete, f'incomplete collection: {len(games)}/{TARGET}')

    provenance = None
    seen, wins, transitions, receipts = set(), 0, Counter(), hashlib.sha256()
    for seed in games:
        current, nodes, natural_win, outcomes, digest = check_game(root/'games'/str(seed), seed)
        require(not seen.intersection(nodes), f'node IDs reused at seed {seed}')
        require(provenance is None or provenance == current, f'provenance drift at seed {seed}')
        provenance = current
        seen.update(nodes)
        wins += int(natural_win)
        transitions.update(outcomes)
        receipts.update(f'{seed} {digest}\n'.encode())
    return dict(complete=complete, games=len(games), expected_games=TARGET, seeds=games,
                rejected_seeds=rejected, pairs=len(seen), natural_wins=wins,
                transitions={name: transitions[a,b] for name,a,b in (
                    ('loss_to_loss', False, False), ('loss_to_win', False, True),
                    ('win_to_loss', True, False), ('win_to_win', True, True))},
                provenance=provenance, collector_sha=COLLECTOR, receipt_set_sha256=receipts.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--workspace', type=Path)
    parser.add_argument('--allow-incomplete', action='store_true')
    parser.add_argument('--complete', action='store_true', help='write complete.json after full validation')
    args = parser.parse_args()
    if not args.complete:
        print(json.dumps(audit(args.root, args.allow_incomplete, workspace=args.workspace), indent=2))
        return
    marker = args.root/'complete.json'
    with (args.root/'locks'/'complete.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not marker.exists():
            workspace = args.workspace or args.root.resolve().parents[2]
            result = audit(args.root, workspace=workspace)
            with tempfile.NamedTemporaryFile(mode='w', dir=args.root, delete=False) as handle:
                json.dump(result, handle, indent=2)
                handle.write('\n')
            Path(handle.name).replace(marker)
    print(marker)


if __name__ == '__main__':
    main()
