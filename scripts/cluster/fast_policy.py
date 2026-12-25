#!/usr/bin/env python3
"""Engineering-only exact natural-shape FP32 policy probes for clean-kd-v1."""
import argparse
from collections import Counter, OrderedDict
from contextlib import closing
import json
from pathlib import Path
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from counterspire.distill import clean_data as data, clean_model as model, vector


def shared_batch(rt, sample):
    """Independently compare the same two collations on the host, then transfer once."""
    from spire.tokenize import batch_to

    if rt.student.tokenizer is not rt.teacher.tokenizer or rt.student.device != rt.teacher.device:
        raise ValueError("expected shared clean tokenizer and execution device")
    student = rt.student.tokenizer.collate([sample])
    teacher = rt.teacher.tokenizer.collate([sample])
    if student.keys() != teacher.keys() or any(not torch.equal(student[k], teacher[k]) for k in student):
        raise ValueError("same-observation encoding differs")
    return batch_to(student, rt.student.device)


def _scores(out, n):
    scores = out["logits"][0, :n].detach().cpu().clone()
    if (scores.dtype != torch.float32 or scores.shape != (n,)
            or torch.isnan(scores).any() or torch.isposinf(scores).any() or not scores.isfinite().any()):
        raise ValueError("invalid original FP32 policy logits")
    return scores


@torch.no_grad()
def fast_position(rt, game, prefix, *, student_forward=None, teacher_forward=None):
    """Same natural singleton shape and forward functions over one verified input."""
    sample = game.sample(rt.student)
    if game.sample(rt.teacher) is not sample:
        raise ValueError("teacher and student samples differ")
    batch = shared_batch(rt, sample)
    student = (student_forward or rt.student.net)(batch)
    teacher = (teacher_forward or rt.teacher.net)(batch)
    s = _scores(student, game.frame.n_actions)
    t = _scores(teacher, game.frame.n_actions)
    value = teacher.get("value")
    if not torch.equal(s.isfinite(), t.isfinite()):
        raise ValueError("same-observation legal support differs")
    if value is None or value.dtype != torch.float32 or value.numel() != 1 or not value.isfinite().all():
        raise ValueError("teacher native value must be a finite FP32 scalar")
    return sample, s, t, float(value.item()), {
        "frame": bytes(game.frame.payload),
        "fingerprint": game.fingerprint(),
        "history": data._history_hash(sample),
        "sample": data._sample_hash(sample),
        "prefix": data._prefix_hash(prefix),
        "actions": torch.from_numpy(np.array(game.frame.actions, copy=True)),
    }


def _key(batch):
    return tuple((name, tuple(x.shape), tuple(x.stride()), x.dtype) for name, x in batch.items())


def _equal_outputs(expected, actual):
    if expected.keys() != actual.keys() or any(not torch.equal(expected[k], actual[k]) for k in expected):
        raise RuntimeError("exact-shape CUDA graph changed FP32 forward outputs")


class ExactGraph:
    """Optional exact singleton CUDA replay. Capture only a recurring natural shape.

    Graphs are bounded by LRU; uncommon shapes always execute eager. This is
    deliberately independent of the old batch/padding path. A fresh capture is
    compared against eager on its first input. QA should compare subsequent
    inputs as well before deployment.
    """
    def __init__(self, net, *, max_graphs=8, min_occurrences=3):
        device = next(net.parameters()).device
        if device.type != "cuda" or net.training or max_graphs < 1 or min_occurrences < 2:
            raise ValueError("exact graph needs a CUDA eval model and bounded cache")
        if not torch.are_deterministic_algorithms_enabled():
            raise ValueError("deterministic algorithm setting required")
        self.net, self.device = net, device
        self.max_graphs, self.min_occurrences = max_graphs, min_occurrences
        self.graphs = OrderedDict()
        self.seen = Counter()
        self.stats = Counter()

    @torch.no_grad()
    def __call__(self, batch):
        if self.net.training or batch["tok_mask"].shape[0] != 1:
            raise ValueError("natural singleton eval inputs required")
        key = _key(batch)
        self.stats["calls"] += 1
        if key in self.graphs:
            self.stats["hits"] += 1
            self.graphs.move_to_end(key)
            graph, inputs, outputs = self.graphs[key]
            for name, tensor in batch.items():
                inputs[name].copy_(tensor)
            graph.replay()
            return {name: tensor.clone() for name, tensor in outputs.items()}
        self.seen[key] += 1
        expected = self.net(batch)
        if self.seen[key] != self.min_occurrences:
            self.stats["eager"] += 1
            return expected
        if len(self.graphs) == self.max_graphs:
            self.graphs.popitem(last=False)
            self.stats["evictions"] += 1
        inputs = {k: v.clone() for k, v in batch.items()}
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):
            for _ in range(2):
                self.net(inputs)
        torch.cuda.current_stream(self.device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            outputs = self.net(inputs)
        graph.replay()
        _equal_outputs(expected, outputs)
        self.graphs[key] = (graph, inputs, outputs)
        self.stats["captures"] += 1
        return expected


def compare_position(expected, actual):
    if (expected[0] is not actual[0] or not torch.equal(expected[1], actual[1])
            or not torch.equal(expected[2], actual[2]) or expected[3] != actual[3]):
        raise RuntimeError("position logits, value or sample mismatch")
    for key, value in expected[4].items():
        check = torch.equal(value, actual[4][key]) if isinstance(value, torch.Tensor) else value == actual[4][key]
        if not check:
            raise RuntimeError(f"position {key} mismatch")


def _measure(fn, device):
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    started = monotonic()
    result = fn()
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    return result, monotonic() - started


def compare_vector(rt, samples, baseline, width):
    """Test old batched path on the exact same real samples, including values."""
    errors = {"student": 0., "teacher": 0., "teacher_value": 0.}
    equal = Counter()
    started = monotonic()
    for i in range(0, len(samples), width):
        batch = vector._batch(rt.student, samples[i:i + width], rt.teacher)
        for row, reference in zip(batch, baseline[i:i + width], strict=True):
            for name, actual, expected in zip(("student", "teacher"), row[:2], reference[:2], strict=True):
                support = expected.isfinite()
                if not torch.equal(actual.isfinite(), support):
                    raise RuntimeError(f"{name} vector legal support changed")
                equal[f"{name}_logits"] += int(torch.equal(expected, actual))
                equal[f"{name}_actions"] += int(expected.argmax() == actual.argmax())
                errors[name] = max(errors[name], float((actual[support] - expected[support]).abs().max()))
            equal["teacher_value"] += int(row[3][1] == reference[2])
            errors["teacher_value"] = max(errors["teacher_value"], abs(row[3][1] - reference[2]))
    return {"width": width, "positions": len(samples), "seconds": monotonic() - started,
            "exact_counts": dict(equal), "max_abs_difference": errors}


def probe(assets, checkpoint, output, *, device, cap, seed, graph=False, vector_width=8):
    if not 900000000001 <= seed <= 900000000016 or not 1 <= cap <= 10000:
        raise ValueError("use a reserved QA seed and bounded decision cap")
    output.mkdir(parents=True, exist_ok=False)
    elapsed = Counter()
    shape_counts = Counter()
    samples, baseline, prefix = [], [], []
    with closing(model.open_runtime(assets, checkpoint, output, device=device, smoke=True)) as rt:
        sg = ExactGraph(rt.student.net) if graph else None
        tg = ExactGraph(rt.teacher.net) if graph else None
        with rt.open(seed) as game, torch.no_grad():
            while not game.done and len(samples) < cap:
                expected, seconds = _measure(lambda: data._position(rt, game, prefix), device)
                elapsed["scalar_position"] += seconds
                actual, seconds = _measure(lambda: fast_position(rt, game, prefix), device)
                elapsed["shared_batch_position"] += seconds
                compare_position(expected, actual)
                if graph:
                    replay, seconds = _measure(lambda: fast_position(rt, game, prefix,
                                               student_forward=sg, teacher_forward=tg), device)
                    compare_position(expected, replay)
                    elapsed["exact_graph_position"] += seconds
                sample, s, t, value, _ = expected
                samples.append(sample)
                baseline.append((s, t, value))
                shape_counts[str(rt.student.tokenizer.shape_of([sample]))] += 1
                prefix.append(int(t.argmax()))
                _, seconds = _measure(lambda: game.step(prefix[-1]), device)
                elapsed["host_step"] += seconds
            terminal = game.fingerprint()
        vector_result = compare_vector(rt, samples, baseline, vector_width)
    result = {"qa_only": True, "seed": seed, "device": device, "positions": len(samples),
              "exact_shared_batch": True, "terminal_fingerprint": terminal,
              "shape_counts": dict(shape_counts), "seconds": dict(elapsed), "vector": vector_result}
    if graph:
        result["graph"] = {"student": dict(sg.stats), "teacher": dict(tg.stats)}
    (output / "report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-json", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True, help="existing QA checkpoint")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=model.QA_SEED)
    parser.add_argument("--cap", type=int, default=64)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--vector-width", type=int, default=8)
    args = parser.parse_args()
    if args.vector_width < 1 or args.root.resolve().is_relative_to(ROOT / "results/clean-kd-v1"):
        parser.error("require positive vector width and fresh QA-only output directory")
    assets = model.local_assets() if args.assets_json is None else model.CleanAssets(
        **{key: Path(value) for key, value in json.loads(args.assets_json.read_text()).items()})
    probe(assets, args.checkpoint, args.root, device=args.device, cap=args.cap, seed=args.seed,
          graph=args.graph, vector_width=args.vector_width)


if __name__ == "__main__":
    main()
