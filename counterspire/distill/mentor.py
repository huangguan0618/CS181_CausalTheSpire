"""Ironclad A10 Rust sessions. Indices are Mentor action classes, never SpireNet rows."""

import json
import subprocess
from contextlib import contextmanager
from itertools import count
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/mentor"
BINARY = CACHE / "upstream/sts2-rs/target/release/examples/counterspire"
WEIGHTS = CACHE / "mentor.e2ew"


class Mentor:
    def __init__(self, binary=BINARY, weights=None):
        self.proc = subprocess.Popen(
            [str(binary)] + ([str(weights)] if weights else []),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        self.ids = count()
        self.lock = Lock()

    def _call(self, op, key, **params):
        with self.lock:
            self.proc.stdin.write(json.dumps(dict(op=op, id=key, **params)) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Mentor worker stopped. Discard all open sessions.")
        result = json.loads(line)
        if "error" in result:
            raise ValueError(result["error"])
        return result["ok"]

    @contextmanager
    def open(self, seed):
        key = next(self.ids)
        frame = self._call("reset", key, seed=seed)
        try:
            yield Session(self, key, frame)
        finally:
            if self.proc.poll() is None:
                self._call("close", key)

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()
        self.proc.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class Session:
    def __init__(self, worker, key, frame):
        self.worker, self.key, self.frame = worker, key, frame

    @property
    def done(self):
        return self.frame["done"]

    def _call(self, op, **params):
        return self.worker._call(op, self.key, **params)

    def inspect(self):
        """Diagnostic only. Never pass the full engine state to a policy."""
        return self._call("state", detail=True)

    def policy(self, tokens=False, *, verify=False):
        """Native Instinct logits and optional policy token arrays with f16 bit fields."""
        return self._call("policy", tokens=tokens, verify=verify)

    def step(self, action):
        self.frame = self._call("step", action=action)
        return self.frame

    def finish(self, *, mentor=True):
        """Native loop. mentor=False uses the end-turn benchmark control."""
        self.frame = self._call("finish", mentor=mentor)
        return self.frame

    @contextmanager
    def fork(self):
        key = next(self.worker.ids)
        self._call("fork", dst=key)
        try:
            yield Session(self.worker, key, self.worker._call("state", key))
        finally:
            if self.worker.proc.poll() is None:
                self.worker._call("close", key)

    def pair(self, student, teacher, continuation):
        """Two isolated one-action interventions. Recreate external policy history per call."""
        if student == teacher:
            raise ValueError("need distinct action classes")
        outcomes = []
        for action in (student, teacher):
            with self.fork() as branch:
                branch.step(action)
                if not branch.done:
                    continuation(branch)
                if not branch.done:
                    raise ValueError("continuation did not reach a natural terminal")
                outcomes.append(branch.frame)
        a, b = outcomes
        return {"natural": a, "alternate": b, "delta": int(b["win"]) - int(a["win"])}
