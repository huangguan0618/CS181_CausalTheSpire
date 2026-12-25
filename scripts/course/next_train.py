"""Plan-driven offline historical replay; never collects games."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace

import numpy as np
import torch

from counterspire.distill import runtime, softkl, softkl_training as st

POOLS = ('sameobs-4m-full/warm-start', 'sameobs-4m-full/dagger',
         'sameobs-4m-r2-full/dagger', 'sameobs-4m-r3-full/dagger',
         'sameobs-4m-r4-full/dagger')
COUNTS = {4: 1274812, 5: 1721292}


def epoch_rng(entry, epoch):
    # Continuations reproduce the order of the archived 2401 scratch controls.
    if entry['shuffle'] == 'legacy':
        return np.random.default_rng(entry['seed'] + epoch)
    return np.random.default_rng(np.random.SeedSequence([entry['seed'], entry['stage'], epoch]))


@torch.no_grad()
def live_disagreement(student, teacher, legal):
    """Minibatch diagnostic only. Disagreement does not imply a harmful action."""
    for x in (student, teacher):
        if not torch.equal(x.isfinite(), legal) or not legal.any(1).all():
            raise ValueError('incompatible action support')
    s, t = (x.detach().float().masked_fill(~legal, -torch.inf) for x in (student, teacher))
    unique = lambda x: (x == x.amax(1, keepdim=True)).sum(1) == 1
    return unique(s) & unique(t) & (s.argmax(1) != t.argmax(1))


def current_loss(logits, teacher, legal, mode):
    if mode not in ('U', 'live'):
        raise ValueError('historical weights and frozen Signed are disabled')
    rows = softkl.kl_rows(logits, teacher, legal)
    mask = live_disagreement(logits, teacher, legal)
    weights = 1.0 + mask.float() if mode == 'live' else None
    return softkl.soft_loss(rows, weights), mask.sum().item()


def read_plan(out, arm):
    plan_path = out.parent.parent / 'plan.json'
    plan = json.loads(plan_path.read_text())
    entry = plan[arm]
    if not isinstance(entry, dict):
        raise ValueError('plan arm must be an object')
    if entry['pools'] not in COUNTS or entry['loss'] not in ('U', 'live'):
        raise ValueError('invalid pools or loss')
    if entry.get('shuffle') not in ('legacy', 'separate'):
        raise ValueError('explicit shuffle protocol required')
    for key in ('epochs', 'steps', 'seed', 'stage'):
        if type(entry[key]) is not int:
            raise ValueError(f'{key} must be an integer')
    if entry['epochs'] < 1 or not 0 < entry['steps'] <= math.ceil(COUNTS[entry['pools']] / 256) * entry['epochs']:
        raise ValueError('invalid epoch/update budget')
    if not math.isfinite(entry['lr']) or entry['lr'] <= 0:
        raise ValueError('invalid learning rate')
    if 'samples' in entry and (type(entry['samples']) is not int or entry['samples'] <= 0):
        raise ValueError('samples must be a positive integer')
    return plan_path, entry


def parent_checkpoint(out, arm, entry):
    parent = entry['parent']
    receipt = None
    if parent.startswith('arm:'):
        name = parent[4:]
        if not name or name == arm or Path(name).name != name or entry['sha256'] is not None:
            raise ValueError('invalid arm parent')
        directory = out.parent / name
        start = directory / (name + '.pt')
        receipt_path = directory / 'checkpoint.json'
        receipt = json.loads(receipt_path.read_text())
        if receipt.get('arm') != name or not receipt.get('identity'):
            raise ValueError('invalid parent receipt')
        manifest = json.loads((directory / 'manifest.json').read_text())
        if receipt['identity'] != manifest['digest']:
            raise ValueError('parent receipt identity mismatch')
        expected = receipt['sha256']
    else:
        start = Path(parent)
        if not start.is_absolute() or not isinstance(entry['sha256'], str) or len(entry['sha256']) != 64:
            raise ValueError('absolute parent requires frozen SHA256')
        expected = entry['sha256']
        # Historical checkpoints use several receipt naming conventions.
        for candidate in (start.parent / 'checkpoint.json', start.with_suffix('.json'),
                          start.parent / (start.stem + '-checkpoint.json')):
            if candidate.exists():
                record = json.loads(candidate.read_text())
                recorded = record.get('sha256', record.get('checkpoint_sha256'))
                if recorded is not None:
                    if recorded != expected:
                        raise ValueError('absolute parent receipt mismatch')
                    receipt = record
                    break
    if runtime.sha256(start) != expected:
        raise ValueError('parent checkpoint hash mismatch')
    if receipt is not None:
        checkpoint = torch.load(start, map_location='cpu', weights_only=True)
        report = checkpoint.get('report', {})
        for key in ('arm', 'identity', 'updates', 'samples_seen'):
            if key in receipt and report.get(key) != receipt[key]:
                raise ValueError(f'parent receipt {key} mismatch')
        if 'updates' in receipt and checkpoint.get('counters', {}).get('updates') != receipt['updates']:
            raise ValueError('parent update counters mismatch')
    return start, receipt


def inputs(root, entry):
    manifest_path = root / 'runs/sameobs-4m-r3-full/run.manifest.json'
    manifest = json.loads(manifest_path.read_text())
    cfg = dict(manifest['dagger'], fast_train=True)
    cfg.update(epochs=entry['epochs'], batch_size=256, lr=entry['lr'],
               min_lr=entry['lr'] * .05, seed=entry['seed'])
    sources, receipts, seen = [], [], set()
    for pool in POOLS[:entry['pools']]:
        directory = root / 'runs' / pool
        protocol_path = directory / 'collect.manifest.json'
        protocol = json.loads(protocol_path.read_text())['protocol']
        if not protocol.get('same_observation'):
            raise ValueError(f'not same-observation: {directory}')
        if protocol['checkpoints']['teacher'] != manifest['protocol']['checkpoints']['teacher']:
            raise ValueError('teacher changed across replay pools')
        rows = sorted((json.loads(line) for line in (directory / 'collect.jsonl').read_text().splitlines()), key=lambda r: int(r['seed']))
        first = 40001 + 1000 * len(receipts)
        expected = range(first, first + (600 if receipts else 200))
        if [int(r['seed']) for r in rows] != list(expected):
            raise ValueError(f'wrong seed range: {pool}')
        for row in rows:
            seed = int(row['seed'])
            if seed in seen:
                raise ValueError('overlapping replay seeds')
            seen.add(seed)
            path = directory / row['shard']
            if path.stat().st_size != row['bytes'] or runtime.sha256(path) != row['sha256']:
                raise ValueError(f'corrupt shard: {path}')
            sources.append((directory, row))
        receipts.append(dict(pool=pool, manifest_sha256=runtime.sha256(protocol_path), rows=rows))
    if sum(r['decisions'] for _, r in sources) != COUNTS[entry['pools']]:
        raise ValueError('historical replay budget mismatch')
    r2 = [r for d, r in sources if d.name == 'dagger' and d.parent.name == 'sameobs-4m-r3-full']
    if [int(r['seed']) for r in r2] != list(range(43001, 43601)):
        raise ValueError('R2 rollout seed coverage mismatch')
    return cfg, sources, receipts


def write_json(path, obj):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--arm', required=True)
    p.add_argument('--preflight', action='store_true')
    p.add_argument('--stop-after', type=int, help='snapshot and exit after this absolute update; budget unchanged')
    p.add_argument('--resume', type=Path)
    p.add_argument('--snapshot-every', type=int, default=250)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    if args.snapshot_every < 1:
        p.error('--snapshot-every must be positive')
    begin = time.monotonic()
    root, out = args.workspace.resolve(), args.output.resolve()
    plan_path, entry = read_plan(out, args.arm)
    start, parent_receipt = parent_checkpoint(out, args.arm, entry)
    cfg, sources, receipts = inputs(root, entry)
    identity = dict(arm=args.arm, config=cfg, pools=receipts, plan_entry=entry,
                    parent_receipt=parent_receipt, start_sha256=runtime.sha256(start),
                    score_sha256=None,
                    code_sha256=runtime.sha256(__file__),
                    training_code_sha256=runtime.sha256(st.__file__), softkl_sha256=runtime.sha256(softkl.__file__))
    identity['digest'] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if args.preflight:
        print(json.dumps(dict(identity=identity, seconds=time.monotonic()-begin), allow_nan=False), flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != identity:
            raise ValueError('existing output requires identical inputs')
        if args.resume is None and any((out / name).exists() for name in ('resume.pt', args.arm + '.pt', 'checkpoint.json')):
            raise ValueError('existing training state requires --resume')
        if args.resume is None:
            # A guarded launch may yield after claiming a manifest but before a snapshot.
            (out / 'steps.jsonl').unlink(missing_ok=True)
    else:
        if args.resume:
            raise ValueError('resume requires existing manifest')
        write_json(manifest_path, identity)
    torch.set_num_threads(1)
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    from spire.evalpanel import load_policy_net
    from spire.host import real_host_spec
    repo = root / 'spirenet-v01150'
    os.environ['SPIREHOST_GAME_DIR'] = str(repo / 'host/game')
    os.environ['SPIREHOST_LOCALIZATION'] = str(repo / 'host/game/fair-localization-eng.json')
    spec = real_host_spec(repo / 'py/configs/hosts/linux.toml')
    net, tok, _, extra = load_policy_net(start, device=args.device, vocab_path=spec.vocab, catalog_path=spec.catalog)
    net.eval().requires_grad_(True)
    policy = SimpleNamespace(net=net, tokenizer=tok, device=args.device)
    data = st.Dataset(sources, cfg, warm_start=True)  # all rows, no historical weights
    total = entry['steps']
    # Determine the exact shuffled prefix, including the one partial historical
    # batch per epoch, before allowing any optimizer update.
    budget_steps = budget_samples = before_last = 0
    for epoch in range(cfg['epochs']):
        for ids in data.batches(data.options[0], tok, epoch_rng(entry, epoch)):
            if budget_steps >= total:
                break
            before_last = budget_samples
            budget_samples += len(ids)
            budget_steps += 1
    target_samples = entry.get('samples', budget_samples)
    if budget_steps != total or not before_last < target_samples <= budget_samples:
        raise ValueError('sample budget must truncate only the final update')
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], fused=args.device.startswith('cuda'))
    scheduler = st.build_scheduler(optimizer, total, cfg)
    ema = st.make_ema(net, cfg['ema_decay']); ema.update_parameters(net)
    done = seen = 0
    if args.resume:
        state = torch.load(args.resume, map_location=args.device, weights_only=True)
        if state['identity'] != identity:
            raise ValueError('resume inputs changed')
        net.load_state_dict(state['net']); ema.load_state_dict(state['ema'])
        optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        done, seen = state['step'], state['samples_seen']
        torch.set_rng_state(state['rng_cpu'].cpu())
        if args.device.startswith('cuda'):
            torch.cuda.set_rng_state_all([x.cpu() for x in state['rng_cuda']])
    def snapshot():
        softkl.atomic_save(out / 'resume.pt', dict(identity=identity, net=net.state_dict(), ema=ema.state_dict(),
            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), step=done, samples_seen=seen,
            rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all() if args.device.startswith('cuda') else []))
    if args.resume:
        log_path = out / 'steps.jsonl'
        # Keep the original attempt separately and publish one canonical row per step.
        history = {}
        for line in log_path.read_bytes().splitlines(keepends=True):
            if line.endswith(b'\n'):
                n = json.loads(line)['step']
                if n <= done:
                    history[n] = line
        if sorted(history) != list(range(1, done+1)):
            raise ValueError('snapshot and log do not agree')
        import shutil
        shutil.copyfile(log_path, out / f'attempt-{time.time_ns()}.jsonl')
        tmp = out / 'steps.tmp'
        tmp.write_bytes(b''.join(history[i] for i in range(1, done+1)))
        tmp.replace(log_path)
    if not 0 <= done <= total or not 0 <= seen <= target_samples:
        raise ValueError('invalid resume counters')
    cursor = replayed_samples = 0
    with (out / 'steps.jsonl').open('a', buffering=1) as log:
        for epoch in range(cfg['epochs']):
            for ids in data.batches(data.options[0], tok, epoch_rng(entry, epoch)):
                cursor += 1
                if cursor > total:
                    break
                if cursor == total:
                    ids = ids[:target_samples - replayed_samples]
                replayed_samples += len(ids)
                if cursor <= done:
                    if cursor == done and replayed_samples != seen:
                        raise ValueError('resume sample counters disagree with batch plan')
                    continue
                if done >= total:
                    break
                tick = time.monotonic()
                batch, teacher, legal = data.batch(ids, policy)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.device.startswith('cuda')):
                    logits = net(batch)['logits']
                if not torch.equal(logits.isfinite(), legal):
                    raise ValueError('policy support mismatch')
                loss, differing = current_loss(logits, teacher, legal, entry['loss'])
                if not loss.isfinite():
                    raise ValueError('nonfinite loss')
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                lr = optimizer.param_groups[0]['lr']
                optimizer.step(); ema.update_parameters(net); scheduler.step()
                done += 1; seen += len(ids)
                record = dict(step=done, epoch=epoch+1, samples_seen=seen, lr=lr, loss=loss.item(),
                    disagreements=differing, attempt=begin,
                    grad=float(grad), seconds=time.monotonic()-tick, elapsed_seconds=time.monotonic()-begin)
                log.write(json.dumps(record, allow_nan=False)+'\n')
                if done % 100 == 0:
                    print(json.dumps(record), flush=True)
                if done % args.snapshot_every == 0:
                    snapshot()
                if args.stop_after is not None and done >= args.stop_after:
                    snapshot()
                    print('STOPPED_RESUMABLE', done, flush=True)
                    return
    if done != total or seen != target_samples:
        raise ValueError('completed budget mismatch')
    snapshot()
    report = dict(identity=identity['digest'], arm=args.arm, updates=done, samples_seen=seen,
                  parent_sha256=identity['start_sha256'],
                  loss_mode=entry["loss"], seconds=time.monotonic()-begin)
    final = out / (args.arm+'.pt')
    if runtime.sha256(start) != identity['start_sha256']:
        raise ValueError('parent checkpoint changed during training')
    softkl.atomic_save(final, dict(format=1, identity=identity['digest'], ema=ema.module.state_dict(), extra=extra,
        counters=dict(version=done, updates=done, samples_seen=seen), report=report))
    report['sha256'] = runtime.sha256(final)
    write_json(out / 'checkpoint.json', report)


if __name__ == '__main__':
    main()
