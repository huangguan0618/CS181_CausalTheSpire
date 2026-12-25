"""Spawn isolated runtime workers and persist results from the coordinator."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import closing
import json
from itertools import islice
import multiprocessing
import os
from time import monotonic


def encode(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def write_manifest(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(encode(data) + b"\n")
    temporary.replace(path)


def read_journal(path, *, repair=False):
    rows = {}
    if not path.exists():
        return rows
    with path.open("r+b" if repair else "rb") as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                if not repair:
                    raise ValueError(f"incomplete final row in {path}")
                stream.truncate(start)
                os.fsync(stream.fileno())
                break
            row = json.loads(line)
            key = row["key"]
            if key in rows:
                raise ValueError(f"duplicate row {key} in {path}")
            rows[key] = row
    return rows


def read_stage(out, name):
    manifest = json.loads((out / f"{name}.manifest.json").read_bytes())
    rows = read_journal(out / f"{name}.jsonl")
    if rows.keys() != set(manifest["keys"]):
        raise ValueError(f"{name} is incomplete in {out}; finish it with --resume")
    return [rows[key] for key in manifest["keys"]]


def _initialize(slots, devices, factory, settings, log_dir):
    global _work
    slot = slots.get()
    device = devices[slot % len(devices)]
    worker_dir = log_dir / f"worker-{slot:02d}"
    worker_dir.mkdir(parents=True, exist_ok=True)
    _work = factory(settings, device, worker_dir)
    print(f"worker {slot} ready pid={os.getpid()} device={device}", flush=True)


def _execute(key, task):
    started = monotonic()
    return {"key": key, **_work(task)}, monotonic() - started


def run_stage(out, name, tasks, protocol, *, resume, workers, devices, factory, settings, max_new=None):
    """Commit one complete task per line, retrying only absent keys."""
    path = out / f"{name}.jsonl"
    manifest_path = out / f"{name}.manifest.json"
    manifest = {"version": 1, "keys": list(tasks), "protocol": protocol}
    if manifest_path.exists():
        if not resume:
            raise FileExistsError(f"{name} already started in {out}; use --resume")
        if encode(manifest) != encode(json.loads(manifest_path.read_bytes())):
            raise ValueError(f"{name} parameters or inputs changed in {out}")
    else:
        if path.exists():
            raise ValueError(f"manifest missing for {path}")
        write_manifest(manifest_path, manifest)
    rows = read_journal(path, repair=resume)
    if not rows.keys() <= tasks.keys():
        raise ValueError(f"unexpected keys in {path}")
    pending = iter((key, task) for key, task in tasks.items() if key not in rows)
    remaining = len(tasks) - len(rows)
    if max_new is not None:
        if max_new < 1:
            raise ValueError("max_new must be positive")
        pending = islice(pending, max_new)
        remaining = min(remaining, max_new)
    count = min(workers, remaining)
    print(f"{name} {out.name}: {len(rows)}/{len(tasks)} committed, {count} workers", flush=True)
    with path.open("ab") as stream:
        if not count:
            return
        ctx = multiprocessing.get_context("spawn")
        with closing(ctx.SimpleQueue()) as slots:
            for slot in range(count):
                slots.put(slot)
            with ProcessPoolExecutor(count, mp_context=ctx, initializer=_initialize,
                                     initargs=(slots, devices, factory, settings, out / name)) as pool:
                active = {pool.submit(_execute, key, task) for key, task in islice(pending, count)}
                completed = len(rows)
                try:
                    while active:
                        done, active = wait(active, return_when=FIRST_COMPLETED)
                        for future in done:
                            row, seconds = future.result()
                            stream.write(encode(row) + b"\n")
                            stream.flush()
                            os.fsync(stream.fileno())
                            completed += 1
                            print(f"{name} {out.name} {completed}/{len(tasks)} key={row['key']} seconds={seconds:.2f}",
                                  flush=True)
                            next_task = next(pending, None)
                            if next_task is not None:
                                active.add(pool.submit(_execute, *next_task))
                finally:
                    for future in active:
                        future.cancel()
