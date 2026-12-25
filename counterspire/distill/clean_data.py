"""Clean-KD FP32, seed-atomic public trajectories and verified H16 forks."""

from contextlib import contextmanager
import gzip
import hashlib
import io
from pathlib import Path
import random
from time import monotonic

import numpy as np
import torch

from . import softkl
from .runtime import sha256, _frame_fingerprint

PROTOCOL = "clean-kd-v1"
HORIZON = 16
MAX_PAIRS = 8


def _hash_arrays(*arrays):
    digest = hashlib.sha256()
    for arr in arrays:
        if arr is None:
            digest.update(b"none")
            continue
        arr = np.asarray(arr)
        digest.update(str(arr.dtype).encode() + repr(arr.shape).encode() + b":")
        digest.update(arr.tobytes())
    return digest.hexdigest()


def _ban_cards(sample):
    # SampleBlock represents absent rows by zeros if another row carries bans.
    from spire.tokenize import MAX_RANDOM_BAN_CARDS
    return (np.zeros(MAX_RANDOM_BAN_CARDS, dtype=np.int16)
            if sample.ban_cards is None else sample.ban_cards)


def _sample_hash(sample):
    arrays = [getattr(sample, name) for name in softkl.BLOCK_FIELDS if name != "ban_cards"]
    return _hash_arrays(*arrays, _ban_cards(sample))


def _history_hash(sample):
    return _hash_arrays(sample.history, _ban_cards(sample))


def _prefix_hash(actions):
    return _hash_arrays(np.asarray(actions, dtype="<i8"))


def _identity(identity, rt=None):
    if (identity.get("protocol") != PROTOCOL or identity.get("panel") not in ("W", "G", "C")
            or any(not isinstance(identity.get(k), str) or len(identity[k]) != 64
                   for k in ("teacher_sha256", "student_sha256"))):
        raise ValueError("invalid clean-KD collection identity")
    if rt is not None:
        if any(rt.provenance.get(k) != identity[k] for k in ("teacher_sha256", "student_sha256")):
            raise ValueError("runtime checkpoint identity differs from collection identity")
        if ("environment_lock" in identity
                and identity["environment_lock"] != rt.provenance.get("environment_lock")):
            raise ValueError("runtime environment lock differs")
        if not rt.same_observation or rt.student.tokenizer is not rt.teacher.tokenizer:
            raise ValueError("clean-KD requires one shared public tokenizer")
        if "device" in identity or "device_provenance" in identity:
            from .clean_train import collection_device
            supplied = {key: identity.get(key) for key in ("device", "device_provenance")}
            if supplied != collection_device(rt.student) or supplied != collection_device(rt.teacher):
                raise ValueError("collection device provenance differs from actual policies")
        for policy in (rt.student, rt.teacher):
            if policy.net.training or any(p.dtype != torch.float32 for p in policy.net.parameters()):
                raise ValueError("clean-KD collection requires FP32 eval policies")
        if any(p.requires_grad for p in rt.teacher.net.parameters()):
            raise ValueError("clean-KD collection requires a frozen teacher")


def _output(game, policy):
    out = game.policy_outputs(policy)
    scores = out["logits"][0, :game.frame.n_actions].detach().cpu().clone()
    if (scores.dtype != torch.float32 or scores.shape != (game.frame.n_actions,)
            or torch.isnan(scores).any() or torch.isposinf(scores).any() or not scores.isfinite().any()):
        raise ValueError("invalid original FP32 policy logits")
    return scores, out.get("value")


def _position(rt, game, prefix):
    sample = game.sample(rt.student)
    if game.sample(rt.teacher) is not sample:
        raise ValueError("teacher and student samples differ")
    # Independently collate with each policy and verify the complete model inputs.
    student_batch, teacher_batch = rt.student.batch([sample]), rt.teacher.batch([sample])
    if student_batch.keys() != teacher_batch.keys() or any(
        not torch.equal(student_batch[k], teacher_batch[k]) for k in student_batch
    ):
        raise ValueError("same-observation encoding differs")
    s, _ = _output(game, rt.student)
    t, value = _output(game, rt.teacher)
    if not torch.equal(s.isfinite(), t.isfinite()):
        raise ValueError("same-observation legal support differs")
    if value is None or value.dtype != torch.float32 or value.numel() != 1 or not value.isfinite().all():
        raise ValueError("teacher native value must be a finite FP32 scalar")
    return sample, s, t, float(value.item()), {
        "frame": bytes(game.frame.payload),
        "fingerprint": game.fingerprint(),
        "history": _history_hash(sample),
        "sample": _sample_hash(sample),
        "prefix": _prefix_hash(prefix),
        "actions": torch.from_numpy(np.array(game.frame.actions, copy=True)),
    }


def _endpoint(game, step, cap):
    """Only public v25 numeric columns and decision kind; no model heads."""
    from spire.schema import G, Table

    if game.done:
        result = game.outcome(allow_cap_timeout=True)
        if result["cap_timeout"]:
            return {"reason": "cap", "step": step}
        return {"reason": "win" if result["win"] else "death", "step": step}
    if step >= cap:
        return {"reason": "cap", "step": step}
    frame = game.frame
    seat = frame.table(Table.SEATS)[0]
    x = [int(frame.gvals[G.TOTAL_FLOOR]), int(frame.gvals[G.ACT_INDEX]),
         *(int(seat[i]) for i in (5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 17, 18)),
         len(frame.table(Table.RELICS)), len(frame.table(Table.POTIONS))]
    return {"reason": "horizon", "step": step, "x": x, "kind": int(frame.gvals[G.KIND])}


def _check_replay(rt, game, payload, step, *, verify_scores=True):
    if game.done or step >= len(payload["positions"]):
        raise RuntimeError(f"natural replay unexpectedly terminated at {step}")
    expected = payload["positions"][step]
    sample = game.sample(rt.student)
    if (game.fingerprint() != expected["fingerprint"]
            or _sample_hash(sample) != expected["sample"]
            or _history_hash(sample) != expected["history"]
            or not np.array_equal(game.frame.actions, expected["actions"].numpy())):
        raise RuntimeError(f"prefix, history or action replay drift at {step}")
    if verify_scores:
        s, _ = _output(game, rt.student)
        t, _ = _output(game, rt.teacher)
        width = len(s)
        if (not torch.equal(s.isfinite(), payload["legal"][step, :width])
                or not torch.equal(t.isfinite(), payload["legal"][step, :width])
                or int(s.argmax()) != int(payload["student_actions"][step])
                or int(t.argmax()) != int(payload["teacher_actions"][step])):
            raise RuntimeError(f"policy replay drift at {step}")


@contextmanager
def _replay(rt, payload, step):
    with rt.open(int(payload["run"]["seed"])) as game:
        for i in range(step + 1):
            _check_replay(rt, game, payload, i, verify_scores=i == step)
            if i != step:
                game.step(int(payload["actor_actions"][i]))
        yield game


def _fork(rt, payload, step, teacher, cap, full):
    started = monotonic()
    with _replay(rt, payload, step) as game:
        first = int(payload["teacher_actions" if teacher else "student_actions"][step])
        game.step(first)
        current = step + 1
        end = None
        while True:
            if not teacher:
                if current < payload["run"]["decisions"]:
                    _check_replay(rt, game, payload, current)
                elif game.fingerprint() != payload["terminal_fingerprint"]:
                    raise RuntimeError(f"natural replay final frame drift at {current}")
            if end is None and (game.done or current == step + HORIZON or current >= cap):
                end = _endpoint(game, current, cap)
            if game.done or current >= cap or (end is not None and not full):
                break
            scores, _ = _output(game, rt.student)
            game.step(int(scores.argmax()))
            current += 1
        final = _endpoint(game, current, cap) if full else None
        if not teacher and full and (current != payload["run"]["decisions"]
                or final["reason"] != payload["run"]["reason"]):
            raise RuntimeError("natural full-branch outcome drift")
    return {"endpoint": end, "final": final, "decisions": current - step,
            "replay_decisions": step, "seconds": monotonic() - started}


def collect_one(rt, path, seed, *, identity, pair_seed=None, max_decisions=10000):
    """Collect one fresh game and its sampled paired nodes, then atomically commit.

    W acts with T, G and C act with frozen S0. The same clean runtime must
    remain unchanged through the complete game and every branch.
    """
    from spire.tokenize import SampleBlock

    _identity(identity, rt)
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if type(seed) is not int or type(max_decisions) is not int or not 1 <= max_decisions <= 10000:
        raise ValueError("invalid collection seed or decision cap")
    if rt.provenance.get("smoke"):
        if not 900000000001 <= seed <= 900000000016:
            raise ValueError("engineering smoke may use only reserved QA game seeds")
    elif max_decisions != 10000:
        raise ValueError("formal collection requires the frozen decision cap")
    panel = identity["panel"]
    if panel != "W" and (type(pair_seed) is not int or not 0 <= pair_seed < 2**32):
        raise ValueError("G and C need a registered pair-sampling RNG seed")
    if panel == "W" and pair_seed is not None:
        raise ValueError("W does not sample paired nodes")
    started = monotonic()
    samples, sl, tl, values, positions, actor_actions = [], [], [], [], [], []
    with torch.no_grad(), rt.open(seed) as game:
        while not game.done and len(samples) < max_decisions:
            sample, s, t, value, position = _position(rt, game, actor_actions)
            samples.append(sample)
            sl.append(s)
            tl.append(t)
            values.append(value)
            positions.append(position)
            action = int((t if panel == "W" else s).argmax())
            actor_actions.append(action)
            game.step(action)
        result = _endpoint(game, len(samples), max_decisions)
        terminal_fingerprint = game.fingerprint()
        floor = int(game.position["floor"])
    if not samples:
        raise ValueError("empty trajectory")
    student = torch.nn.utils.rnn.pad_sequence(sl, batch_first=True, padding_value=-torch.inf)
    teacher = torch.nn.utils.rnn.pad_sequence(tl, batch_first=True, padding_value=-torch.inf)
    payload = {
        "version": PROTOCOL, "identity": dict(identity), "pair_seed": pair_seed,
        "decision_cap": max_decisions, "terminal_fingerprint": terminal_fingerprint,
        "run": {"seed": str(seed), "decisions": len(samples), "win": result["reason"] == "win",
                "capped": result["reason"] == "cap", "reason": result["reason"], "floor": floor},
        "block": softkl.pack_block(SampleBlock.from_samples(samples)),
        "student": student, "teacher": teacher, "legal": student.isfinite(),
        "student_actions": student.argmax(1), "teacher_actions": teacher.argmax(1),
        "teacher_values": torch.tensor(values, dtype=torch.float32),
        "positions": positions, "actor_actions": torch.tensor(actor_actions, dtype=torch.long),
        "pairs": [],
    }
    # Candidate selection uses the action arrays alone, excluding game outcome.
    disagreements = torch.where(payload["student_actions"] != payload["teacher_actions"])[0].tolist()
    selected = [] if panel == "W" else sorted(random.Random(pair_seed).sample(
        disagreements, min(MAX_PAIRS, len(disagreements))))
    with torch.no_grad():
        for step in selected:
            natural = _fork(rt, payload, step, False, max_decisions, full=panel == "C")
            alternate = _fork(rt, payload, step, True, max_decisions, full=panel == "C")
            payload["pairs"].append({"step": step, "student": natural, "teacher": alternate})
    payload["seconds"] = monotonic() - started
    _validate(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Seed-atomic and lossless; no arbitrary half-precision shard ceiling.
    archive = io.BytesIO()
    torch.save(payload, archive)
    from .mentor_data import atomic
    atomic(path, gzip.compress(archive.getbuffer(), compresslevel=1, mtime=0))
    return dict(payload["run"], sha256=sha256(path), bytes=path.stat().st_size, pairs=len(selected))


def _validate(payload):
    from spire.tokenize import SampleBlock
    from spire.proto import parse_frame

    identity = payload["identity"]
    _identity(identity)
    run = payload["run"]
    n = run["decisions"]
    cap = payload["decision_cap"]
    if (payload["version"] != PROTOCOL or not 1 <= n <= cap <= 10000
            or run["reason"] not in ("win", "death", "cap")
            or run["win"] != (run["reason"] == "win") or run["capped"] != (run["reason"] == "cap")
            or str(int(run["seed"])) != run["seed"]):
        raise ValueError("invalid collection outcome")
    block = softkl.unpack_block(payload["block"], SampleBlock)
    if len(block) != n or len(payload["positions"]) != n:
        raise ValueError("incomplete trajectory")
    s, t, legal = (payload[k] for k in ("student", "teacher", "legal"))
    if (s.dtype != torch.float32 or t.dtype != torch.float32 or legal.dtype != torch.bool
            or s.ndim != 2 or s.shape != t.shape or s.shape != legal.shape or len(s) != n
            or not legal.any(1).all() or not torch.equal(s.isfinite(), legal)
            or not torch.equal(t.isfinite(), legal)
            or not (torch.isneginf(s[~legal]).all() and torch.isneginf(t[~legal]).all())):
        raise ValueError("invalid stored FP32 legal support")
    values = payload["teacher_values"]
    if values.dtype != torch.float32 or values.shape != (n,) or not values.isfinite().all():
        raise ValueError("invalid native values")
    for key, scores in (("student_actions", s), ("teacher_actions", t)):
        actions = payload[key]
        if actions.dtype != torch.long or not torch.equal(actions, scores.argmax(1)):
            raise ValueError("original argmax differs from stored action")
    actor = payload["teacher_actions" if identity["panel"] == "W" else "student_actions"]
    if not torch.equal(payload["actor_actions"], actor):
        raise ValueError("wrong trajectory actor")
    prefix = []
    for i, (sample, pos) in enumerate(zip(block, payload["positions"], strict=True)):
        frame = parse_frame(pos["frame"], verify_hashes=True)
        if (_frame_fingerprint(pos["frame"]) != pos["fingerprint"]
                or frame.is_terminal or frame.n_actions != sample.n_actions or not np.array_equal(frame.actions, pos["actions"].numpy())
                or legal[i, sample.n_actions:].any()
                or _sample_hash(sample) != pos["sample"]
                or _history_hash(sample) != pos["history"]
                or _prefix_hash(prefix) != pos["prefix"]):
            raise ValueError(f"corrupt original state, support or prefix at {i}")
        prefix.append(int(actor[i]))
    candidates = torch.where(payload["student_actions"] != payload["teacher_actions"])[0].tolist()
    if identity["panel"] == "W":
        expected = []
        if payload["pair_seed"] is not None:
            raise ValueError("W has a pair sampling seed")
    else:
        expected = sorted(random.Random(payload["pair_seed"]).sample(candidates, min(MAX_PAIRS, len(candidates))))
    if [p["step"] for p in payload["pairs"]] != expected:
        raise ValueError("sampled pair steps differ from the frozen disagreement sampling rule")
    for pair in payload["pairs"]:
        step = pair["step"]
        for side in ("teacher", "student"):
            branch = pair[side]
            ep = branch["endpoint"]
            if ep["reason"] not in ("win", "death", "cap", "horizon") or not step < ep["step"] <= min(step + HORIZON, cap):
                raise ValueError("invalid H16 endpoint")
            if ep["reason"] == "horizon":
                if ep["step"] != step + HORIZON or len(ep["x"]) != 16 or not 0 <= ep["kind"] < 32:
                    raise ValueError("invalid public endpoint features")
            if branch["replay_decisions"] != step or branch["decisions"] < ep["step"] - step:
                raise ValueError("invalid branch cost")
            final = branch["final"]
            if identity["panel"] == "C":
                if final is None or final["reason"] not in ("win", "death", "cap"):
                    raise ValueError("C is missing a full-branch outcome")
                if final["step"] != step + branch["decisions"] or final["step"] < ep["step"]:
                    raise ValueError("C branch length differs")
            elif final is not None or branch["decisions"] != ep["step"] - step:
                raise ValueError("G exceeds the H16 horizon")
        s_ep = pair["student"]["endpoint"]
        if s_ep["step"] != min(n, step + HORIZON):
            raise ValueError("natural branch endpoint time differs from trajectory")
        if s_ep["step"] == n and s_ep["reason"] != run["reason"]:
            raise ValueError("natural branch endpoint result differs from trajectory")


def read_shard(path, *, identity=None):
    path = Path(path)
    with gzip.open(path, "rb") as stream:
        payload = torch.load(io.BytesIO(stream.read()), map_location="cpu", weights_only=True)
    if identity is not None and payload["identity"] != identity:
        raise ValueError("shard provenance differs")
    _validate(payload)
    return payload | {"sha256": sha256(path)}


# Public label/diagnostic API lives in a separate module to keep collection readable.
from .clean_data_labels import build_labels, mechanism_report
