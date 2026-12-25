"""Lockstep C# hosts, one shared network per policy, independent history per lane."""
from contextlib import ExitStack, contextmanager, closing
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import replace
from time import monotonic

from . import stages


@contextmanager
def lanes(rt, count, out):
    if not rt.same_observation or count < 1:
        raise ValueError("positive vector width and same-observation policies required")
    with ExitStack() as stack:
        workers = []
        for i in range(count):
            lane = copy(rt)
            lane._hosts, lane._session_open = {}, False
            lane.host_config = replace(rt.host_config, log_path=str(out / f"lane-{i}.log"))
            workers.append(stack.enter_context(closing(lane)))
        yield workers


def _packed(policy, teacher, batch):
    import torch
    with ExitStack() as stack:
        raw = []
        policies = [policy]
        if teacher is not None:
            policies.append(teacher)
            stack.enter_context(teacher.net.act_score_out.register_forward_hook(
                lambda module, args, output: raw.append(output)))
        outputs = [p.net(batch) for p in policies]
        parts = []
        width = outputs[0]["logits"].shape[1]
        for output in outputs:
            parts.extend([output["logits"].float(), output["value"].reshape(-1, 1).float()])
        if teacher is not None:
            parts.append(raw.pop().reshape(batch["act_mask"].shape[0], width).float())
        return torch.cat(parts, dim=1)


class Replay:
    """One fixed-policy FP32 graph per rollout group, recaptured only on shape growth."""
    def __init__(self):
        self.shape = self.graph = self.policies = None
        self.captures = 0

    def run(self, policy, samples, teacher):
        import torch
        from spire.model import GraphRunner
        from spire.tokenize import batch_to

        identity = (id(policy.net), id(teacher.net) if teacher else None)
        if self.policies and identity != self.policies:
            raise ValueError("cannot reuse a graph across policies")
        self.policies = identity
        tok = policy.tokenizer
        natural = tok.shape_of(samples)
        if self.shape is None or not self.shape.fits(natural):
            shape = GraphRunner.pad_shape(natural)
            if self.shape:
                shape = type(shape)(*map(max, zip(self.shape.astuple(), shape.astuple())))
            self.shape = shape
            self.graph = None
            self.inputs = batch_to(tok.collate(samples, shape=shape), policy.device)
            side = torch.cuda.Stream(device=policy.device)
            side.wait_stream(torch.cuda.current_stream(policy.device))
            with torch.cuda.stream(side):
                for _ in range(2):
                    _packed(policy, teacher, self.inputs)
            torch.cuda.current_stream(policy.device).wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=side, capture_error_mode="thread_local"):
                self.output = _packed(policy, teacher, self.inputs)
            self.captures += 1
        else:
            host = tok.collate(samples, shape=self.shape)
            for k,v in self.inputs.items():
                v.copy_(host[k], non_blocking=True)
        self.graph.replay()
        return self.output[:len(samples)]


def _batch(policy, samples, teacher=None, replay=None):
    """FP32, recover close decisions with the scalar kernel. Preserve raw teacher scores."""
    import torch
    with torch.no_grad():
        device_result = (_packed(policy, teacher, policy.batch(samples)) if replay is None
                         else replay.run(policy, samples, teacher))
        packed = device_result.cpu()
        width = (packed.shape[1]-2)//3 if teacher is not None else packed.shape[1]-1
    result = []
    for row, sample in zip(packed, samples, strict=True):
        n = sample.n_actions
        s = row[:n]
        t = row[width+1:width+1+n] if teacher is not None else None
        for logits in (s, t):
            if logits is None:
                continue
            if not logits.isfinite().any() or (logits.isnan() | logits.isposinf()).any():
                raise ValueError("invalid policy output")
            if (len(samples) > 1 or replay is not None) and n > 1:
                a, b = logits.topk(2).values.tolist()
                if b != float("-inf") and a-b <= .001 * max(1., abs(a), abs(b)):
                    break
        else:
            record = (s, t, row[2*width+2:2*width+2+n],
                      (row[width].item(), row[2*width+1].item())) if t is not None else (s, None, None, None)
            result.append(record)
            continue
        result.append(_batch(policy, [sample], teacher)[0])
    return result


def _step(pair):
    session, action = pair
    session.step(action)


def rollout(workers, seeds, policy, *, out=None, teacher=None, trace=False, limit=10000, replay=None):
    """One bounded batch. Trace mode is diagnostic only, never score a truncated prefix."""
    if not seeds or len(seeds) > len(workers) or limit < 1:
        raise ValueError("invalid batch")
    stages._seeds(seeds)
    if teacher is not None:
        from spire.schema import G
        from . import softkl
    started = monotonic()
    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(seeds)))
        def start(pair):
            lane, seed = pair
            return lane._reset_host(seed, is_teacher=False)

        from .runtime import Session
        games = [Session(host, frame, policy, seed=seed)
                 for seed, (host, frame) in zip(seeds, pool.map(start, zip(workers, seeds)), strict=True)]
        paths = [[] for _ in games]
        data = [[[] for _ in range(6)] for _ in games]
        for _ in range(limit):
            active = [i for i, game in enumerate(games) if not game.done]
            if not active:
                break
            samples = [games[i].sample(policy) for i in active]
            rows = _batch(policy, samples, teacher, replay)
            actions = []
            for i, sample, (s, t, raw, values) in zip(active, samples, rows, strict=True):
                g = games[i]
                action = int(s.argmax())
                actions.append((g, action))
                if trace:
                    paths[i].append([g.fingerprint(), action, int(t.argmax()) if t is not None else None])
                elif teacher is not None:
                    v = g.frame.gvals
                    pos = tuple(int(v[k]) for k in (G.TOTAL_FLOOR, G.ACT_INDEX, G.KIND, G.KIND_SUB, G.SEAT_SCREEN0))
                    for col, value in zip(data[i], (sample, s, t, raw, values, pos), strict=True):
                        col.append(value)
            list(pool.map(_step, actions))
        results = {}
        for i, (g, seed) in enumerate(zip(games, seeds, strict=True)):
            if trace:
                row = [paths[i], g.fingerprint()]
            elif teacher is not None:
                if not g.done:
                    raise RuntimeError(f"collection seed {seed} exceeded limit")
                row = softkl.save_trajectory(out, seed, started, *data[i], g.outcome(), "student", True, 0, [])
            else:
                row = stages._finish(g, policy, seed, 0, record_cap_timeout=True)
            results[str(seed)] = row
        return results


def prefix(rt, seeds, limit, teacher, out, replay=None):
    with lanes(rt, len(seeds), out) as workers:
        return rollout(workers, seeds, rt.student, teacher=rt.teacher if teacher else None, trace=True, limit=limit, replay=replay)


def groups(seeds, width):
    if not 1 <= width <= 64:
        raise ValueError("invalid number of lanes")
    seeds = stages._seeds(seeds)
    return {str(i // width): seeds[i:i+width] for i in range(0, len(seeds), width)}


def _actor(params, device, directory):
    from multiprocessing.util import Finalize
    from scripts.distill.run import load_runtime
    settings, width, paths, graph = params
    stack = ExitStack()
    Finalize(None, stack.close, exitpriority=10)
    rt = stack.enter_context(closing(load_runtime(settings, device, directory)))
    workers = stack.enter_context(lanes(rt, width, directory))
    policies = {str(i): rt.load_arm(p) for i, p in paths.items()}

    def work(batch):
        # Graph growth must not depend on prior batches or resume order.
        replay = {i: Replay() for i in (policies or {"collect": None})} if graph else {}
        if not policies:
            rows = rollout(workers, batch, rt.student, teacher=rt.teacher, out=directory, replay=replay.get("collect"))
            return {"rows": rows}
        arms = {i: rollout(workers, batch, p, replay=replay.get(i)) for i, p in policies.items()}
        return {"rows": {str(s): {"seed": str(s), "arms": {i: a[str(s)] for i, a in arms.items()}}
                         for s in batch}}
    return work


def run(out, settings, seeds, devices, width, *, paths=None, graph=False):
    """Commit whole groups. Never mix old scalar rows or regroup lanes on resume."""
    import os
    from . import runtime, parallel, sameobs

    paths = paths or {}
    stage = "eval" if paths else "collect"
    out.mkdir(exist_ok=True, parents=True)
    tasks = groups(seeds, width)
    protocol = {"vector_version": 1, "cuda_graph": graph, "groups": tasks,
                "models": {k: runtime.sha256(settings[k]) for k in ("student","teacher","ratings","host_config")},
                "width": width, "arms": {str(i): runtime.sha256(p) for i,p in paths.items()}}
    expected = {"version": 1, "keys": list(map(str, seeds)), "protocol": protocol}
    sameobs.require_manifest(out / (stage+".manifest.json"), expected, True)
    name = stage+"_batches"
    parallel.run_stage(out, name, tasks, protocol, resume=True, workers=len(devices), devices=devices,
                       factory=_actor, settings=(settings, width, paths, graph))
    rows = []
    for group in parallel.read_stage(out, name):
        if set(group["rows"]) != set(map(str,tasks[group["key"]])):
            raise ValueError("invalid group membership")
        for seed in tasks[group["key"]]:
            row = group["rows"][str(seed)]
            if row["seed"] != str(seed):
                raise ValueError("seed mismatch")
            rows.append(dict(row, key=str(seed)))
    if not paths:
        sameobs.committed_shards(out, {r["key"]:r for r in rows}, expected["keys"])
    tmp = out / (stage+".tmp")
    with tmp.open("wb") as stream:
        for row in rows:
            stream.write(parallel.encode(row)+b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(out / (stage+".jsonl"))
    return rows
