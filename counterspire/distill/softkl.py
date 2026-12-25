"""Compact, seed-atomic trajectories and legal-support Soft-KL."""

from contextlib import ExitStack
import gzip
import io
import os
from pathlib import Path
import shutil
from time import monotonic

import numpy as np
import torch


FORMAT = 1
GIB = 1 << 30
MAX_SHARD_BYTES = 20 << 20
TEACHER_SHARD_BYTES = 12 << 20
RUN_LIMIT = 9 * GIB
BLOCK_FIELDS = ("types", "raw", "rel", "edges", "cond", "counts", "history", "ban_cards")
LABELS = ("baseline", "random_30", "selective_30", "full_uniform", "full_leverage_weighted")
HYBRID_LABELS = ("baseline", "teacher_only", "hybrid_uniform", "hybrid_leverage_weighted")


def disk_preflight(out, seeds, rollout_policy="student", *, dagger_seeds=None):
    if dagger_seeds is not None:
        maximum = len(seeds) * TEACHER_SHARD_BYTES + len(dagger_seeds) * MAX_SHARD_BYTES
        existing = sum(path.stat().st_size for path in out.glob("*/collect/worker-*/seed-*.pt"))
        free = shutil.disk_usage(out).free
        # Allow 1 GiB for final checkpoints, concurrent resume snapshots and journals.
        if free + existing < maximum + 3 * GIB or free < 2 * GIB:
            raise RuntimeError("same-observation collection and checkpoint disk budget is unsafe")
        print(f"disk maximum_collection_bytes={maximum} filesystem_free_bytes={free}", flush=True)
        return
    shard_bytes, limit = ((TEACHER_SHARD_BYTES, 5 * GIB) if rollout_policy == "teacher"
                          else (MAX_SHARD_BYTES, 8 * GIB))
    maximum = len(seeds) * shard_bytes
    existing = sum(path.stat().st_size for path in out.glob("collect/worker-*/seed-*.pt"))
    if maximum >= limit or shutil.disk_usage(out).free + existing < max(RUN_LIMIT, maximum) + 2 * GIB:
        raise RuntimeError("Soft-KL shard budget or filesystem free space is unsafe")
    print(f"disk maximum_shard_bytes={shard_bytes} maximum_collection_bytes={maximum} "
          f"filesystem_free_bytes={shutil.disk_usage(out).free}", flush=True)


def atomic_save(path, payload, *, compressed=False, shard_limit=MAX_SHARD_BYTES):
    temporary = path.with_suffix(".tmp")
    try:
        if compressed:
            # One bounded in-memory archive per worker, then one atomic disk write.
            archive = io.BytesIO()
            torch.save(payload, archive)
            packed = gzip.compress(archive.getbuffer(), compresslevel=1, mtime=0)
            if len(packed) > shard_limit:
                raise RuntimeError(f"{path.name} needs {len(packed)} bytes, above the shard limit")
            with temporary.open("wb") as stream:
                stream.write(packed)
                stream.flush()
                os.fsync(stream.fileno())
        else:
            torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path.stat().st_size


def pack_block(block):
    return {name: None if (arr := getattr(block, name)) is None else torch.from_numpy(arr)
            for name in BLOCK_FIELDS} | {"edge_counts": torch.from_numpy(np.diff(block.edge0))}


def load_shard(path):
    with gzip.open(path, "rb") as stream:
        data = torch.load(io.BytesIO(stream.read()), map_location="cpu", weights_only=True)
    if data["version"] != FORMAT or data["meta"]["floor"].numel() != data["run"]["decisions"]:
        raise ValueError(f"invalid Soft-KL shard {path}")
    return data


def unpack_block(data, block_class):
    block = block_class(**{name: None if data[name] is None else data[name].numpy()
                           for name in BLOCK_FIELDS})
    block.set_edge_counts(data["edge_counts"].numpy())
    return block


def target_logits(teacher, teacher_raw, legal):
    """Condition the teacher policy on student support, using raw scores on disjoint rows."""
    supported = (torch.isfinite(teacher) & legal).any(dim=-1, keepdim=True)
    return torch.where(supported, teacher, teacher_raw).masked_fill(~legal, -torch.inf)


def kl_rows(student, teacher, legal, temperature=1.0):
    """KL(teacher || student) on the stored student support."""
    student = (student.float() / temperature).masked_fill(~legal, -torch.inf)
    teacher = (teacher.float() / temperature).masked_fill(~legal, -torch.inf)
    log_s = student.log_softmax(dim=-1).masked_fill(~legal, 0)
    log_t = teacher.log_softmax(dim=-1)
    log_t = log_t.masked_fill(~torch.isfinite(log_t), 0)
    return (teacher.softmax(dim=-1) * (log_t - log_s)).sum(dim=-1)


def soft_loss(rows, weights=None):
    return rows.mean() if weights is None else (rows * weights).sum() / weights.sum()


def rollout_action(student, teacher, raw, rollout_policy):
    if rollout_policy == "student":
        return int(student.argmax()), False
    legal = torch.isfinite(student)
    teacher_action = int(teacher.argmax())
    if legal[teacher_action]:
        return teacher_action, False
    return int(target_logits(teacher, raw, legal).argmax()), True


def collect_one(rt, worker_dir, max_decisions, seed, *, rollout_policy="student", same_observation=False):
    from spire.schema import G, Kind
    from spire.tokenize import SampleBlock

    started = monotonic()
    samples, student, teacher, teacher_raw, values, positions = [], [], [], [], [], []
    student_raw, student_scores, teacher_scores = [], [], []
    fallbacks = 0
    capture_student_raw = rollout_policy == "teacher" and not same_observation
    with ExitStack() as stack:
        stack.enter_context(rt.teacher.net.act_score_out.register_forward_hook(
            lambda module, args, output: teacher_scores.append(output)))
        if capture_student_raw:
            stack.enter_context(rt.student.net.act_score_out.register_forward_hook(
                lambda module, args, output: student_scores.append(output)))
        session = stack.enter_context(rt.open(seed))
        while not session.done:
            if len(samples) >= max_decisions:
                raise RuntimeError(f"seed {seed} exceeded {max_decisions} decisions")
            samples.append(session.sample(rt.student))
            scores = session.policy_outputs(rt.student)
            peer = session.policy_outputs(rt.teacher)
            width = session.frame.n_actions
            # A single readback per policy also records its optional value head.
            s = _prediction(scores, width, student_scores.pop()[0, :width] if student_scores else None)
            raw = teacher_scores.pop()[0, :width]
            t = _prediction(peer, width, raw)
            student.append(s[:width])
            if capture_student_raw:
                student_raw.append(s[width:2 * width])
            teacher.append(t[:width])
            teacher_raw.append(t[width:2 * width])
            values.append((s[-1], t[-1]))
            gvals = session.frame.gvals
            positions.append((int(gvals[G.TOTAL_FLOOR]), int(gvals[G.ACT_INDEX]),
                              int(gvals[G.KIND]), int(gvals[G.KIND_SUB]),
                              int(gvals[G.SEAT_SCREEN0])))
            action, fallback = rollout_action(s[:width], t[:width], t[width:2 * width], rollout_policy)
            session.step(action)
            fallbacks += fallback
            if len(samples) in (50, 100, 200):
                print(f"trajectory seed={seed} decisions={len(samples)} "
                      f"seconds={monotonic() - started:.2f}", flush=True)
        outcome = session.outcome()

    return save_trajectory(worker_dir, seed, started, samples, student, teacher, teacher_raw, values, positions,
                           outcome, rollout_policy, same_observation, fallbacks, student_raw)


def save_trajectory(worker_dir, seed, started, samples, student, teacher, teacher_raw, values, positions,
                    outcome, rollout_policy, same_observation, fallbacks, student_raw):
    """Common, seed-atomic shard writer for scalar and vector actors."""
    from spire.schema import Kind
    from spire.tokenize import SampleBlock
    capture_student_raw = rollout_policy == "teacher" and not same_observation
    original = torch.nn.utils.rnn.pad_sequence(student, batch_first=True, padding_value=-torch.inf)
    peer = torch.nn.utils.rnn.pad_sequence(teacher, batch_first=True, padding_value=-torch.inf)
    raw = torch.nn.utils.rnn.pad_sequence(teacher_raw, batch_first=True, padding_value=-torch.inf)
    legal = torch.isfinite(original)
    if (not legal.any(dim=1).all() or not torch.isfinite(peer).any(dim=1).all()
            or not torch.isfinite(raw[legal]).all() or torch.isnan(original).any() or torch.isnan(peer).any()):
        raise ValueError(f"invalid model logits for seed {seed}")
    target = target_logits(peer, raw, legal)
    kl = kl_rows(original, target, legal).clamp_min_(0)
    if same_observation:
        if not torch.equal(legal, torch.isfinite(peer)) or fallbacks:
            raise ValueError(f"same-observation legal support differs for seed {seed}")
        if not kl.isfinite().all() or not torch.tensor(values).isfinite().all():
            raise ValueError(f"non-finite same-observation KL or values for seed {seed}")
    positions = torch.tensor(positions, dtype=torch.int16)
    run = {"seed": str(seed), "win": outcome["win"], "floor": int(outcome["floor"]),
           "decisions": len(samples), "disjoint_support": int((~(torch.isfinite(peer) & legal).any(1)).sum())}
    if rollout_policy == "teacher":
        run.update(rollout_policy=rollout_policy, teacher_action_fallbacks=fallbacks)
    if same_observation:
        run["mean_kl"] = float(kl.mean())
    block = SampleBlock.from_samples(samples)
    half = [x.to(torch.float16) for x in (original, peer, raw)]
    if any(not torch.equal(torch.isfinite(x), torch.isfinite(y))
           for x, y in zip((original, peer, raw), half, strict=True)):
        raise ValueError(f"fp16 logit overflow for seed {seed}")
    payload = {"version": FORMAT, "run": run, "block": pack_block(block),
               "student": half[0], "teacher": half[1], "teacher_raw": half[2], "legal": legal,
               "meta": {"floor": positions[:, 0], "act": positions[:, 1],
                        "kind": positions[:, 2], "kind_sub": positions[:, 3],
                        "screen_kind": positions[:, 4], "kl_t_s": kl,
                        "is_disagree": original.argmax(1) != peer.argmax(1),
                        "macro": (positions[:, 2] != Kind.COMBAT) & (positions[:, 2] != Kind.CARD_SELECT),
                        "values": torch.tensor(values, dtype=torch.float32)}}
    if capture_student_raw:
        raw_student = torch.nn.utils.rnn.pad_sequence(student_raw, batch_first=True, padding_value=-torch.inf)
        payload["student_raw"] = raw_student.to(torch.float16)
        if not torch.equal(torch.isfinite(raw_student), torch.isfinite(payload["student_raw"])):
            raise ValueError(f"fp16 raw student logit overflow for seed {seed}")
    path = worker_dir / f"seed-{seed}.pt"
    size = atomic_save(path, payload, compressed=True,
                       shard_limit=TEACHER_SHARD_BYTES if rollout_policy == "teacher" else MAX_SHARD_BYTES)
    if same_observation:
        from .runtime import sha256

        run = {**run, "sha256": sha256(path)}
    elapsed = monotonic() - started
    print(f"shard seed={seed} decisions={len(samples)} bytes={size} seconds={elapsed:.2f} "
          f"win={run['win']} floor={run['floor']}", flush=True)
    return run | {"shard": str(path.relative_to(worker_dir.parent.parent)), "bytes": size,
                  "seconds": elapsed}


def _prediction(outputs, width, raw=None):
    logits = outputs["logits"][0, :width].float()
    value = outputs.get("value")
    value = logits.new_full((1,), float("nan")) if value is None else value.reshape(1).float()
    return torch.cat((logits, value) if raw is None else (logits, raw.float(), value)).cpu()
