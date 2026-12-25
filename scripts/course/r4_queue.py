"""Train the three signed R4 arms and run the fixed 500-game quick evaluation."""

from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from scripts.course.ours_launch_guard import smi


ARMS = ("R4USigned", "R4WSigned", "R4WEarlySigned")
GPUS = ("0", "1", "2", "3")
GROUPS = tuple(range(840001, 840513, 16))
MAX_ATTEMPTS = 3
PYTHON = sys.executable
GPU_BUSY = (b"occupied", b"yielding immediately", b"BlockingIOError")


@dataclass
class Job:
    key: str
    arguments: tuple
    result: Path


@dataclass
class Worker:
    job: Job
    process: subprocess.Popen
    log: Path


def announce(*message):
    print(timestamp(), *message, flush=True)


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def open_lock(path):
    stream = path.open("a")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        return None
    return stream


def read_json(path):
    return json.loads(path.read_bytes())


def is_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class Queue:
    def __init__(self, root, workspace):
        self.root = root
        self.workspace = workspace
        self.previous = workspace / "runs/course-r2-tune-20261222/play/results/confirm"
        self.play = root / "play"
        self.locks = root / "locks"
        self.logs = root / "logs"
        self.plan = read_json(root / "plan.json")
        if not isinstance(self.plan, dict) or set(self.plan) != set(ARMS):
            raise ValueError("plan.json must contain exactly the three signed R4 arms")
        for arm, config in self.plan.items():
            if (not isinstance(config, dict) or not is_hash(config.get("parent_sha256"))
                    or any(type(config.get(field)) is not int or config[field] <= 0
                           for field in ("updates", "samples_seen"))):
                raise ValueError(f"invalid checkpoint requirements in plan.json for {arm}")
        for directory in (self.logs, self.locks):
            directory.mkdir(exist_ok=True)
        self.active = {}
        self.checkpoints = {}
        self.failures = {}
        self.retry_jobs = {}
        self.retry_gpus = {}

    def checkpoint(self, arm):
        directory = self.root / "train" / arm
        receipt = directory / "checkpoint.json"
        checkpoint = directory / f"{arm}.pt"
        if not receipt.is_file():
            return None
        stats = tuple((s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
                      for s in (receipt.stat(), checkpoint.stat()))
        cached = self.checkpoints.get(arm)
        if cached is None or cached[0] != stats:
            expected = {field: self.plan[arm][field]
                        for field in ("parent_sha256", "updates", "samples_seen")}
            expected["arm"] = arm
            fields = read_json(receipt)
            if (not isinstance(fields, dict) or any(fields.get(k) != v for k, v in expected.items())
                    or not is_hash(fields.get("sha256")) or sha256(checkpoint) != fields["sha256"]):
                raise ValueError(f"invalid checkpoint receipt for {arm}")
            cached = self.checkpoints[arm] = (stats, fields["sha256"])
        return checkpoint, cached[1]

    def collect(self):
        arms = {}
        jobs = []
        for arm in ARMS:
            status = arms[arm] = {"checkpoint_sha256": None, "groups_committed": 0,
                                  "missing_groups": list(GROUPS)}
            try:
                checkpoint = self.checkpoint(arm)
                directory = self.play / arm
                groups = {seed for seed in GROUPS if (directory / f"{seed}.json").is_file()}
                if groups:
                    manifest = read_json(directory / "manifest.json")
                    if not checkpoint or manifest != {"arm": arm, "sha256": checkpoint[1]}:
                        raise ValueError(f"evaluation checkpoint differs from trained arm {arm}")
                    unpaired = sorted(seed for seed in groups
                                      if not (directory / f"{seed}.receipt.json").is_file())
                    if unpaired:
                        raise ValueError(f"{arm} missing evaluation receipts for {unpaired}")
            except (OSError, ValueError) as exc:
                status["error"] = str(exc)
                continue
            status["groups_committed"] = len(groups)
            status["missing_groups"] = [seed for seed in GROUPS if seed not in groups]
            if checkpoint:
                status["checkpoint_sha256"] = checkpoint[1]
            else:
                jobs.append(Job(f"train-{arm}", (
                    "r4_fit", "--arm", arm, "--workspace", self.workspace, "--out", self.root,
                    "--device", "cuda:0",
                ), self.root / "train" / arm / "checkpoint.json"))

        for index, seed in enumerate(GROUPS):
            for arm, status in arms.items():
                digest = status["checkpoint_sha256"]
                if digest is None or seed not in status["missing_groups"]:
                    continue
                path = self.root / "train" / arm / f"{arm}.pt"
                jobs.append(Job(f"play-{arm}-{index}", (
                    "next_play", "run", "--workspace", self.workspace, "--out", self.play,
                    "--previous", self.previous, "--arm", arm, "--checkpoint", path,
                    "--expected-sha", digest, "--shard-index", index, "--shard-count", len(GROUPS),
                ), self.play / arm / f"{seed}.json"))
        return arms, jobs

    def record_failure(self, key, detail):
        attempts = self.failures.get(key, {}).get("attempts", 0) + 1
        self.failures[key] = {"attempts": attempts, "last_error": detail}
        self.retry_jobs[key] = time.monotonic() + 60
        announce("failed", key, f"{attempts}/{MAX_ATTEMPTS}", detail)

    def reap(self):
        for gpu, worker in list(self.active.items()):
            code = worker.process.poll()
            if code is None:
                continue
            del self.active[gpu]
            job = worker.job
            announce("exit", gpu, job.key, code)
            if code == 0 and job.result.is_file():
                self.failures.pop(job.key, None)
                continue
            with worker.log.open("rb") as log:
                log.seek(max(0, worker.log.stat().st_size - 4096))
                tail = log.read()
            if any(value in tail for value in GPU_BUSY):
                self.retry_gpus[gpu] = time.monotonic() + 45
                continue
            self.record_failure(job.key, f"exit {code} without a confirmed result; see logs/{worker.log.name}")

    def available(self, gpu):
        if gpu in self.active or time.monotonic() < self.retry_gpus.get(gpu, 0):
            return False
        if (self.locks / f"reserve-{gpu}").exists():
            return False
        try:
            used, util = map(int, smi("-i", gpu, "--query-gpu=memory.used,utilization.gpu").split(","))
            return used <= 768 and util <= 5 and not smi("-i", gpu, "--query-compute-apps=pid")
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            announce("GPU probe failed", gpu, exc)
            self.retry_gpus[gpu] = time.monotonic() + 45
            return False

    def dispatch(self, jobs):
        running = {worker.job.key for worker in self.active.values()}
        for gpu in GPUS:
            if not self.available(gpu):
                continue
            for job in jobs:
                if job.key in running or time.monotonic() < self.retry_jobs.get(job.key, 0):
                    continue
                # The child guard retains this lease if the dispatcher is restarted mid-job.
                lease = open_lock(self.locks / f"{job.key}.dispatch")
                if lease is None:
                    continue
                with lease:
                    if job.result.exists() or (self.locks / f"reserve-{gpu}").exists():
                        continue
                    log = self.logs / f"{job.key}-{time.time_ns()}.log"
                    module, *arguments = job.arguments
                    command = ["nice", "-n", "19", PYTHON, "-m", "scripts.course.r4_guard", gpu,
                               PYTHON, "-u", "-m", f"scripts.course.{module}", *map(str, arguments)]
                    try:
                        with log.open("w") as stdout:
                            process = subprocess.Popen(command, cwd=self.root / "src", stdout=stdout,
                                                       stderr=subprocess.STDOUT, pass_fds=(lease.fileno(),))
                    except OSError as exc:
                        self.record_failure(job.key, f"could not launch on GPU {gpu}: {exc}")
                        self.retry_gpus[gpu] = time.monotonic() + 45
                        break
                    self.active[gpu] = Worker(job, process, log)
                    running.add(job.key)
                    announce("start", gpu, job.key, process.pid, log.name)
                    break

    def summarize(self):
        log = self.logs / "summary.log"
        with log.open("a") as stdout:
            code = subprocess.run(
                [PYTHON, "-u", "-m", "scripts.course.next_play", "summarize", "--out", str(self.play)],
                cwd=self.root / "src", stdout=stdout, stderr=subprocess.STDOUT,
            ).returncode
        if code == 0:
            return True
        self.record_failure("summary", f"next_play summarize exited {code}; see logs/{log.name}")
        return False

    def exhausted(self, key):
        return self.failures.get(key, {}).get("attempts", 0) >= MAX_ATTEMPTS

    def write_status(self, arms, finished, stopped):
        status = dict(
            updated_utc=timestamp(), finished=finished, stopped=stopped, evaluation=arms,
            group_width=16, groups_per_arm=len(GROUPS), games_scored_per_arm=getattr(self, "games_scored_per_arm", 500),
            active={gpu: {"job": worker.job.key, "pid": worker.process.pid, "log": worker.log.name}
                    for gpu, worker in self.active.items()},
            failures=self.failures,
        )
        temporary = self.root / ".status.json.tmp"
        temporary.write_text(json.dumps(status, indent=2) + "\n")
        temporary.replace(self.root / "status.json")

    def run(self):
        while True:
            self.reap()
            arms, jobs = self.collect()
            pending = [job for job in jobs if not self.exhausted(job.key)]
            complete = not jobs and all("error" not in status for status in arms.values())
            finished = stopped = False
            if not self.active and complete:
                if time.monotonic() >= self.retry_jobs.get("summary", 0):
                    finished = self.summarize()
                stopped = self.exhausted("summary")
            elif not self.active and not pending:
                stopped = True
            if pending:
                self.dispatch(pending)
            self.write_status(arms, finished, stopped)
            if finished or stopped:
                announce("finished" if finished else "stopped", len(arms), "arms")
                return 0 if finished else 1
            time.sleep(6 if self.active else 25)


def main():
    root = Path(os.environ["NEXT_RUN"]).resolve(strict=True)
    workspace = Path(os.environ["W"]).resolve(strict=True)
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        raise ValueError("r4_queue requires physical GPU indices and an unset CUDA_VISIBLE_DEVICES")
    queue = Queue(root, workspace)
    lock = open_lock(queue.locks / "queue")
    if lock is None:
        raise SystemExit("signed R4 queue already running")
    with lock:
        return queue.run()


if __name__ == "__main__":
    sys.exit(main())
