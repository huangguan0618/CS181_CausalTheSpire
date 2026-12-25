"""Versioned compact Rust rollout protocol. Token arrays are read-only views."""

import json
import struct
import subprocess

import numpy as np

from .mentor import BINARY, WEIGHTS

HEADER = struct.Struct("<6I")


def parse(buffer, offset=0):
    status, floor, n, a, p, combat = HEADER.unpack_from(buffer, offset)
    offset += HEADER.size
    if status:
        if status not in (1, 2, 3):
            raise ValueError("unknown terminal")
        return dict(
            win=status == 1, game_floor=floor, decisions=n, capped=status == 3
        ), offset
    if not n or a < 2 or combat > 1:
        raise ValueError("invalid decision")

    def field(count, dtype):
        nonlocal offset
        array = np.frombuffer(buffer, dtype=dtype, count=count, offset=offset)
        offset += array.nbytes
        return array

    t = dict(
        cat=field(n * 32, "<i2"),
        cont_f16=field(n * 210, "<u2"),
        sec=field(n, "u1"),
        tok_flags=field(n, "u1"),
        cls_tok=field(a, "<u2"),
        cls_kind=field(a, "u1"),
        pool_tok=field(p, "<u2"),
        pool_vid=field(p, "<u2"),
        pool_w_f16=field(p, "<u2"),
        is_combat=bool(combat),
    )
    return dict(game_floor=floor, tokens=t), offset


class Engine:
    def __init__(self, binary=BINARY, weights=WEIGHTS):
        self.proc = subprocess.Popen(
            [binary, weights], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.proc.stdin.close()
        self.proc.wait()
        self.proc.stdout.close()

    def call(self, items):
        if not items:
            return {}
        self.proc.stdin.write(b"@" + json.dumps(dict(items=items)).encode() + b"\n")
        self.proc.stdin.flush()
        head = self.proc.stdout.read(8)
        if len(head) != 8:
            raise RuntimeError("Rust worker died")
        (size,) = struct.unpack("<Q", head)
        raw = self.proc.stdout.read(size)
        if len(raw) != size or raw[:4] != b"\x01\0\0\0":
            raise ValueError("bad Rust buffer")
        result = {}
        off = 4
        for k, op, arg in items:
            if op in ("fork", "drop"):
                continue
            if k in result:
                raise ValueError("one decision per game")
            frame, end = parse(raw, off)
            frame["data"] = memoryview(raw)[off:end]
            result[k] = frame
            off = end
        if off != size:
            raise ValueError("invalid frame lengths")
        return result
