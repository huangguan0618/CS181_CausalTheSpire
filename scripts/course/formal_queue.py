"""Dispatch formal causal-cohort training and its fixed 500-game quick evaluation."""

from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.course.check_causal import COHORTS, is_hash, sha256
from scripts.course.ours_launch_guard import smi


MODELS = ("ScratchU", "R3")
SUFFIXES = ("AllTeacher", "MatchedTeacher", "PositiveOnly", "SignedNorm", "Signed", "RandomMatched")
ARMS = tuple((model, model + suffix) for suffix in SUFFIXES for model in MODELS)
EXCLUDED = {"ScratchU": {"941110"}, "R3": set()}
GPUS = ("0", "1", "2")
GROUPS = range(840001, 840513, 16)
PYTHON = sys.executable


@dataclass
class Worker:
    key: str
    process: subprocess.Popen
    log: Path


def announce(*message):
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), *message, flush=True)


def open_lock(path):
    stream = path.open("a")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        return None
    return stream


def cohort_status(root, model):
    expected = {str(seed) for seed in COHORTS[model][1]} - EXCLUDED[model]
    directory = root / model / "games"
    try:
        entries = {entry.name: entry for entry in directory.iterdir()}
    except FileNotFoundError:
        entries = {}
    committed = {
        seed for seed in expected & entries.keys()
        if all((entries[seed] / name).is_file()
               for name in ("receipt.json", "rows.json", "samples.pt"))
    }
    missing = sorted(expected - committed)
    unexpected = sorted(entries.keys() - expected)
    return dict(expected_games=len(expected), committed_games=len(committed),
                missing_seeds=missing, unexpected_entries=unexpected,
                ready=not missing and not unexpected)


class Queue:
    def __init__(self, root, workspace):
        self.root = root
        self.workspace = workspace
        self.source = workspace / "runs/course-causal-1224"
        self.previous = workspace / "runs/course-r2-tune-20261222/play/results/confirm"
        self.play = root / "play"
        self.locks = root / "locks"
        self.logs = root / "logs"
        plan = json.loads((root / "plan.json").read_bytes())
        if (not isinstance(plan, dict) or set(plan) != {arm for _, arm in ARMS}
                or any(not isinstance(config, dict) for config in plan.values())):
            raise ValueError("plan.json must contain exactly the 12 formal arm configurations")
        for directory in (self.locks, self.logs):
            directory.mkdir(exist_ok=True)
        self.active = {}
        self.retry_jobs = {}
        self.retry_gpus = {}
        self.checkpoints = {}
        self.summary_after = 0
        self.summary_error = None

    def checkpoint(self, model, arm):
        directory = self.root / "train" / arm
        receipt = directory / "checkpoint.json"
        checkpoint = directory / f"{arm}.pt"
        if not directory.exists():
            return None
        stats = tuple((s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
                      for s in (receipt.stat(), checkpoint.stat()))
        cached = self.checkpoints.get(arm)
        if cached is None or cached[0] != stats:
            fields = json.loads(receipt.read_bytes())
            if (fields.get("arm") != arm or fields.get("parent_sha256") != COHORTS[model][0]
                    or not is_hash(fields.get("identity")) or not is_hash(fields.get("sha256"))
                    or sha256(checkpoint) != fields["sha256"]):
                raise ValueError(f"invalid checkpoint receipt for {arm}")
            cached = self.checkpoints[arm] = (stats, fields["sha256"], fields["identity"])
        return checkpoint, cached[1], cached[2]

    def refresh(self):
        cohorts = {model: cohort_status(self.source, model) for model in MODELS}
        arms = {}
        for model, arm in ARMS:
            status = arms[arm] = {"model": model, "checkpoint": None, "groups_committed": 0}
            try:
                status["checkpoint"] = self.checkpoint(model, arm)
            except (AttributeError, OSError, ValueError) as exc:
                status["error"] = str(exc)
            arm_dir = self.play / arm
            groups = {seed for seed in GROUPS if (arm_dir / f"{seed}.json").is_file()}
            if groups:
                try:
                    manifest = json.loads((arm_dir / 'manifest.json').read_bytes())
                    if not status["checkpoint"] or manifest != {"arm":arm,"sha256":status["checkpoint"][1]}:
                        status["error"] = "evaluation checkpoint differs from trained arm"
                except (ValueError,OSError) as exc:
                    status["error"] = str(exc)
                unpaired = {seed for seed in groups if not (arm_dir / f"{seed}.receipt.json").is_file()}
                if unpaired:
                    status["error"] = f"missing evaluation receipts for {sorted(unpaired)}"
                groups -= unpaired
            status["groups_committed"] = len(groups)
            status["missing_groups"] = [seed for seed in GROUPS if seed not in groups]
        for model in MODELS:
            trained = [status for status in arms.values()
                       if status["model"] == model and status["checkpoint"]]
            if len({status["checkpoint"][2] for status in trained}) > 1:
                for status in trained:
                    status["error"] = "training identity does not match the other checkpoints for this model"
        return cohorts, arms

    def jobs(self, cohorts, arms):
        for model in MODELS:
            needs_training = any(status["model"] == model and status["checkpoint"] is None
                                 for status in arms.values())
            if needs_training and cohorts[model]["ready"]:
                yield f"train-{model}", [
                    "formal_fit", "--workspace", self.workspace, "--source", self.source,
                    "--out", self.root, "--model", model, "--device", "cuda:0",
                ], None
        for index, seed in enumerate(GROUPS):
            for _, arm in ARMS:
                status = arms[arm]
                if not status["checkpoint"] or "error" in status or seed not in status["missing_groups"]:
                    continue
                path, digest, _ = status["checkpoint"]
                yield f"play-{arm}-{index}", [
                    "next_play", "run", "--workspace", self.workspace, "--out", self.play,
                    "--previous", self.previous, "--arm", arm, "--checkpoint", path,
                    "--expected-sha", digest, "--shard-index", index,
                    "--shard-count", len(GROUPS),
                ], self.play / arm / f"{seed}.json"

    def reap(self):
        for gpu, worker in list(self.active.items()):
            code = worker.process.poll()
            if code is None:
                continue
            del self.active[gpu]
            announce("exit", gpu, worker.key, code)
            if code == 0:
                # A work item can return successfully when its group lock was busy.
                self.retry_jobs[worker.key] = time.monotonic() + 6
                continue
            with worker.log.open("rb") as log:
                log.seek(max(0, worker.log.stat().st_size - 4000))
                tail = log.read()
            busy = any(value in tail for value in (b"occupied", b"yielding immediately", b"BlockingIOError"))
            self.retry_gpus[gpu] = time.monotonic() + (45 if busy else 15)
            if not busy:
                self.retry_jobs[worker.key] = time.monotonic() + 300

    def dispatch(self, jobs):
        running = {worker.key for worker in self.active.values()}
        for gpu in GPUS:
            if gpu in self.active or (self.locks / f"reserve-{gpu}").exists():
                continue
            if time.monotonic() < self.retry_gpus.get(gpu, 0):
                continue
            try:
                used, util = map(int, smi("-i", gpu, "--query-gpu=memory.used,utilization.gpu").split(","))
                if used > 768 or util > 5 or smi("-i", gpu, "--query-compute-apps=pid"):
                    continue
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                announce("GPU probe failed", gpu, exc)
                self.retry_gpus[gpu] = time.monotonic() + 45
                continue
            for key, args, result in jobs:
                if key in running or time.monotonic() < self.retry_jobs.get(key, 0):
                    continue
                lease = open_lock(self.locks / f"{key}.dispatch")
                if lease is None:
                    continue
                with lease:
                    # The evaluator owns its group lock. Probe it and release before launch.
                    if result is not None:
                        result.parent.mkdir(parents=True, exist_ok=True)
                        group_lock = open_lock(result.with_suffix(".lock"))
                        if group_lock is None:
                            continue
                        with group_lock:
                            if result.exists():
                                continue
                    else:
                        # A previous dispatcher may have finished training just before releasing this lease.
                        model = key.removeprefix("train-")
                        try:
                            if all(self.checkpoint(model, model + suffix) for suffix in SUFFIXES):
                                continue
                        except (AttributeError, OSError, ValueError):
                            # The trainer reports a detailed receipt error in its job log.
                            pass
                    if (self.locks / f"reserve-{gpu}").exists():
                        break
                    log = self.logs / f"{key}-{time.time_ns()}.log"
                    command = ["nice", "-n", "19", PYTHON, "-m", "scripts.course.next_guard", gpu,
                               PYTHON, "-u", "-m", f"scripts.course.{args[0]}", *map(str, args[1:])]
                    try:
                        with log.open("w") as stdout:
                            process = subprocess.Popen(command, cwd=self.root / "src", stdout=stdout,
                                                       stderr=subprocess.STDOUT, pass_fds=(lease.fileno(),))
                    except OSError as exc:
                        announce("launch failed", gpu, key, exc)
                        self.retry_gpus[gpu] = time.monotonic() + 45
                        break
                    self.active[gpu] = Worker(key, process, log)
                    running.add(key)
                    announce("start", gpu, key, process.pid, log.name)
                    break

    def summarize(self):
        log = self.logs / "summary.log"
        with log.open("a") as stdout:
            code = subprocess.run(
                [PYTHON, "-u", "-m", "scripts.course.next_play", "summarize", "--out", str(self.play)],
                cwd=self.root / "src", stdout=stdout, stderr=subprocess.STDOUT,
            ).returncode
        if code == 0:
            self.summary_error = None
            return True
        self.summary_error = f"next_play summarize exited {code}; see logs/{log.name}"
        self.summary_after = time.monotonic() + 300
        announce(self.summary_error)
        return False

    def write_status(self, cohorts, arms, finished):
        evaluation = {}
        for arm, status in arms.items():
            evaluation[arm] = dict(status)
            checkpoint = evaluation[arm].pop("checkpoint")
            evaluation[arm]["checkpoint_sha256"] = checkpoint[1] if checkpoint else None
            evaluation[arm]["training_identity"] = checkpoint[2] if checkpoint else None
        status = dict(
            updated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            finished=finished, training=cohorts, evaluation=evaluation,
            group_width=16, groups_per_arm=len(GROUPS), games_scored_per_arm=500,
            reserved_gpus=[gpu for gpu in GPUS if (self.locks / f"reserve-{gpu}").exists()],
            active={gpu: {"job": worker.key, "pid": worker.process.pid, "log": worker.log.name}
                    for gpu, worker in self.active.items()},
            summary_error=self.summary_error,
        )
        temporary = self.root / ".status.json.tmp"
        temporary.write_text(json.dumps(status, indent=2) + "\n")
        temporary.replace(self.root / "status.json")

    def run(self):
        while True:
            self.reap()
            cohorts, arms = self.refresh()
            complete = all(status["checkpoint"] and "error" not in status
                           and status["groups_committed"] == len(GROUPS)
                           for status in arms.values())
            finished = False
            if complete and not self.active and time.monotonic() >= self.summary_after:
                finished = self.summarize()
            if not complete:
                jobs = list(self.jobs(cohorts, arms))
                if jobs:
                    self.dispatch(jobs)
            self.write_status(cohorts, arms, finished)
            if finished:
                announce("finished", len(arms), "arms")
                return
            time.sleep(6 if self.active else 25)


def main():
    root = Path(os.environ["NEXT_RUN"]).resolve(strict=True)
    workspace = Path(os.environ["W"]).resolve(strict=True)
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        raise ValueError("formal_queue requires physical GPU indices and an unset CUDA_VISIBLE_DEVICES")
    queue = Queue(root, workspace)
    lock = open_lock(queue.locks / "queue")
    if lock is None:
        raise SystemExit("formal queue already running")
    with lock:
        queue.run()


if __name__ == "__main__":
    main()
