"""Start only on a free GPU. Formal evaluation can opt into finishing a batch."""

import fcntl
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def smi(*args):
    return subprocess.check_output(
        ["nvidia-smi", *args, "--format=csv,noheader,nounits"], text=True, timeout=8
    ).strip()


def run(index, command):
    if "CUDA_VISIBLE_DEVICES" in os.environ or not index.isdigit() or not command:
        raise ValueError("require physical GPU index and a command")
    gpu = smi("-i", index, "--query-gpu=uuid")
    with (Path.home() / f".counterspire-{gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def pids():
            return [
                int(p)
                for p in smi("-i", index, "--query-compute-apps=pid").splitlines()
            ]

        for _ in range(2):
            uuid, used, util = smi(
                "-i", index, "--query-gpu=uuid,memory.used,utilization.gpu"
            ).split(", ")
            if pids() or int(used) > 768 or int(util) > 5:
                raise SystemExit(f"GPU {index} occupied, exiting")
            time.sleep(1)
        if pids():
            raise SystemExit("GPU occupied")
        root = os.environ.get("NEXT_RUN")
        finish_batch = bool(
            root and index in ("0", "1", "2")
            and command[1:5] == ["-u", "-m", "scripts.course.next_play", "run"]
            and (Path(root) / "locks" / "finish-active-batch").is_file()
        )
        if finish_batch:
            print("finish-active-batch", index, flush=True)
        stopping = False

        def terminate(*args):
            nonlocal stopping
            stopping = True

        signal.signal(signal.SIGTERM, terminate)
        child = subprocess.Popen(
            command,
            start_new_session=True,
            env=dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=uuid,
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
                PYTHONUNBUFFERED="1",
                PYTHONDONTWRITEBYTECODE="1",
                CUBLAS_WORKSPACE_CONFIG=":4096:8",
            ),
        )
        print("GPU", index, uuid, "group", child.pid, flush=True)
        try:
            while child.poll() is None:
                if stopping:
                    raise SystemExit(143)
                for pid in (() if finish_batch else pids()):
                    try:
                        if os.getpgid(pid) != child.pid:
                            raise SystemExit(
                                "new external GPU process, yielding immediately"
                            )
                    except ProcessLookupError:
                        pass
                time.sleep(2)
            return child.returncode
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()


if __name__ == "__main__":
    sys.exit(run(sys.argv[1], sys.argv[2:]))
