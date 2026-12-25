"""Frozen, same-observation audit with batched teacher disagreement screening.

Keep the student trajectory, all counterfactual continuations and the selected
teacher actions on the original scalar replay path. Only the initial scan of
the teacher is batched. Batch arithmetic can perturb ties; replay near ties
as singleton samples, and fail closed if the selected action still drifts.
"""
import math
import random

from . import stages


def _teacher_rows(teacher, samples):
    import torch

    with torch.no_grad():
        logits = teacher.net(teacher.batch(samples))["logits"]
        if logits.ndim != 2 or logits.shape[0] != len(samples):
            raise ValueError("invalid batched teacher output")
        # One readback, including right padding. Ignore padding below.
        return logits.tolist()


def _scores(raw, width, student):
    if len(raw) < width or width != len(student):
        raise ValueError("teacher and student action rows do not align")
    scores = [None if x == -math.inf else x for x in raw[:width]]
    if any((a is None) != (b is None) or (b is not None and not math.isfinite(b))
           for a, b in zip(student, scores)):
        raise ValueError("invalid teacher logits or legal support")
    return scores


def _flush(teacher, pending, candidates):
    samples = [row[0] for row in pending]
    outputs = _teacher_rows(teacher, samples)
    for (sample, node), raw in zip(pending, outputs, strict=True):
        s = node["student_logits"]
        t = _scores(raw, sample.n_actions, s)
        legal = sorted((x for x in t if x is not None), reverse=True)
        if (len(pending) > 1 and len(legal) > 1 and
                legal[0] - legal[1] <= 1e-3 * max(1., abs(legal[0]), abs(legal[1]))):
            t = _scores(_teacher_rows(teacher, [sample])[0], sample.n_actions, s)
        target = stages._greedy(t)
        if target != node["student_action"]:
            candidates.append(dict(node, teacher_action=target))
    pending.clear()


def collect(rt, seeds, *, max_nodes_per_seed, max_decisions, sample_seed, batch_size=64, control_trace=False):
    """Collect only the fields needed by the same-observation audit replay."""
    if not rt.same_observation or rt.teacher.tokenizer is not rt.student.tokenizer:
        raise ValueError("batched audit requires same-observation policies")
    if min(batch_size, max_nodes_per_seed, max_decisions) < 1 or sample_seed is None:
        raise ValueError("invalid audit limits or missing sampling seed")
    nodes, runs = [], []
    for seed in stages._seeds(seeds):
        prefix, hashes, pending, candidates = [], [], [], []
        with rt.open(seed) as game:
            while not game.done and len(prefix) < max_decisions:
                hashes.append(game.fingerprint())
                scores = stages._score(game, rt.student)
                action = stages._greedy(scores)
                # Same tokenizer: cached sample includes history and cycle
                # bans for this decision, before the action is applied.
                pending.append((game.sample(rt.student), {
                    "step": len(prefix), "student_action": action,
                    "student_logits": scores, **game.position}))
                game.step(action)
                prefix.append(action)
                if len(pending) == batch_size:
                    _flush(rt.teacher, pending, candidates)
            run = stages._finish(game, rt.student, seed, 0)
            if control_trace:
                import hashlib
                run['terminal_hash'] = game.fingerprint()
                run['action_hash'] = hashlib.sha256(str(prefix).encode()).hexdigest()
        if pending:
            _flush(rt.teacher, pending, candidates)
        size = min(max_nodes_per_seed, len(candidates))
        rng = random.Random(f"{sample_seed}:{seed}")
        for idx in sorted(rng.sample(range(len(candidates)), size)):
            node = candidates[idx]
            step = node["step"]
            nodes.append(dict(node, seed=seed, id=stages._node_id(rt, seed, prefix[:step]),
                              character=rt.character, ascension=rt.ascension,
                              provenance=rt.provenance, prefix=prefix[:step],
                              replay_hashes=hashes[:step + 1]))
        runs.append(dict(run, decisions=len(prefix), trainable_disagreements=len(candidates)))
    return nodes, runs


def one(rt, seed):
    """Drop-in replacement for scripts.distill.cf_audit.one."""
    from scripts.distill import cf_audit
    if getattr(rt.student, "audit_graph", None) is not None:
        from .vector import Replay
        rt.student.audit_graph = Replay()
    return cf_audit.one(rt, seed, collector=collect)
