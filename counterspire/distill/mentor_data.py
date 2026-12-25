"""Self-contained, compressed per-game shards. No privileged states."""

import json
import os
import struct
import zlib
from pathlib import Path

import numpy as np

from .mentor_batch import parse

ROW = struct.Struct("<IIii")
NAN = -2


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def save(path, meta, examples):
    rows = bytearray()
    for i, (data, t, b) in enumerate(examples):
        rows.extend(ROW.pack(len(data), len(t), b, meta["effects"].get(str(i), NAN)))
        rows.extend(data)
        rows.extend(np.asarray(t, dtype="<f4").tobytes())
    meta["count"] = len(examples)
    atomic(
        path,
        json.dumps(meta, sort_keys=True, allow_nan=False).encode()
        + b"\n"
        + zlib.compress(rows, 1),
    )


def head(path):
    with open(path, "rb") as f:
        return json.loads(f.readline())


def read(path):
    with open(path, "rb") as f:
        meta = json.loads(f.readline())
        raw = zlib.decompress(f.read())
    steps = [b["step"] for b in meta["branches"]]
    computed = {
        str(b["step"]): int(b["win"]) - int(meta["outcome"]["win"])
        for b in meta["branches"]
        if not b["capped"]
    }
    if (
        meta["outcome"]["capped"]
        or len(set(steps)) != len(steps)
        or any(not 0 <= i < meta["count"] for i in steps)
        or computed != meta["effects"]
        or meta["count"] != meta["outcome"]["decisions"]
    ):
        raise ValueError(f"invalid branch history {path}")
    pos = 0
    for i in range(meta["count"]):
        n, a, b, y = ROW.unpack_from(raw, pos)
        pos += ROW.size
        r, end = parse(raw, pos)
        t = np.frombuffer(raw, dtype="<f4", count=a, offset=end)
        if (
            end != pos + n
            or len(r["tokens"]["cls_tok"]) != a
            or not np.isfinite(t).all()
            or not 0 <= b < a
            or y != meta["effects"].get(str(i), NAN)
            or (y != NAN and b == int(t.argmax()))
        ):
            raise ValueError(f"bad row {i} of {path}")
        yield r["tokens"], t, b, int(t.argmax()), np.nan if y == NAN else y
        pos = end + 4 * a
    if pos != len(raw):
        raise ValueError("trailing data")


def exclusive(fn):
    """Lock a stage across devices, including manifest creation."""
    import fcntl
    import functools

    @functools.wraps(fn)
    def guarded(out, *args, **kwargs):
        p = Path(out).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        with (p.parent / ("." + p.name + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fn(out, *args, **kwargs)

    return guarded
