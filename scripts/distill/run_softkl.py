"""Run resumable Ironclad trajectory collection, offline Soft-KL, and paired evaluation."""

import argparse
import fcntl
from functools import partial
from multiprocessing.util import Finalize
import os
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.distill import run as prior
from counterspire.distill import parallel, runtime, softkl
from counterspire.paired_run_compare import compare_run_outcomes


def collect_worker(settings, device, log_dir):
    runtime_settings, rollout_policy = settings
    rt = prior.load_runtime(runtime_settings, device, log_dir)
    Finalize(None, rt.close, exitpriority=10)
    return partial(softkl.collect_one, rt, log_dir, 10000, rollout_policy=rollout_policy)


def collect(out, settings, protocol, args):
    softkl.disk_preflight(out, args.collect_seeds, args.rollout_policy)
    rows = parallel.read_journal(out / "collect.jsonl", repair=args.resume)
    committed = {out / row["shard"]: row["bytes"] for row in rows.values()}
    for path, expected_bytes in committed.items():
        if not path.is_file() or path.stat().st_size != expected_bytes:
            raise ValueError(f"missing or incomplete committed shard {path}")
    for path in out.glob("collect/worker-*/seed-*.*"):
        if path not in committed and path.suffix in (".pt", ".tmp"):
            path.unlink()
    parallel.run_stage(out, "collect", {str(seed): seed for seed in args.collect_seeds}, protocol,
                       resume=args.resume, workers=args.workers, devices=args.devices,
                       factory=collect_worker, settings=(settings, args.rollout_policy))


def evaluate(out, settings, protocol, arms, args):
    from tempfile import TemporaryDirectory

    eval_out = out / "evaluation"
    eval_out.mkdir(exist_ok=True)
    hybrid = args.rollout_policy == "teacher"
    labels = softkl.HYBRID_LABELS if hybrid else softkl.LABELS
    comparisons = ((1, 2), (2, 3)) if hybrid else ((1, 2), (3, 4))
    options = {"max_decisions": 10000, "record_cap_timeout": True}
    # A resumed legacy journal contains natural terminal outcomes only.
    parallel.run_stage(eval_out, "eval", {str(seed): seed for seed in args.eval_seeds},
                       {**protocol, "arms": {str(i): runtime.sha256(path) for i, path in arms.items()}},
                       resume=args.resume, workers=args.workers, devices=args.devices,
                       factory=prior.make_worker, settings=("eval", settings, options, arms))
    rows = parallel.read_stage(eval_out, "eval")
    paths = {i: eval_out / f"arm-{i}.jsonl" for i in range(len(labels))}
    with TemporaryDirectory(dir=eval_out) as scratch:
        for i, path in paths.items():
            temporary = Path(scratch) / path.name
            prior.write_runs(temporary, (row["arms"][str(i)] for row in rows))
            temporary.replace(path)
    stats = {
        "arms": {name: {**compare_run_outcomes(paths[0], paths[i]),
                        "cap_timeouts": sum(row["arms"][str(i)].get("cap_timeout", False) for row in rows)}
                 for i, name in enumerate(labels)},
        "paired": {f"arm_{after}_vs_arm_{before}": compare_run_outcomes(paths[before], paths[after])
                   for before, after in comparisons},
    }
    parallel.write_manifest(out / "summary.json", stats)
    print("arm                          win%     delta pp   average floor   McNemar p   cap timeouts", flush=True)
    for name, row in stats["arms"].items():
        print(f"{name:27} {row['intervention_win_rate']:6.1%} "
              f"{100 * row['win_rate_difference']:+12.2f} "
              f"{row['intervention_mean_floor']:14.2f} {row['mcnemar_exact_two_sided_p']:11.4g}"
              f" {row['cap_timeouts']:14d}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--devices", type=lambda value: value.split(","), default=[f"cuda:{i}" for i in range(4)])
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--rollout-policy", choices=("teacher", "student"), default="student")
    parser.add_argument("--collect-seeds", type=int, nargs="+")
    parser.add_argument("--collect-dir", type=Path, action="append", default=[],
                        help="completed student-rollout pool to merge with teacher rollouts (repeatable)")
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=list(range(20001, 20301)))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    hybrid = args.rollout_policy == "teacher"
    if args.collect_seeds is None:
        first = 31001 if hybrid else 30001
        args.collect_seeds = list(range(first, first + 400))
    if args.collect_dir and not hybrid:
        parser.error("--collect-dir requires --rollout-policy teacher")
    if hybrid and not (args.collect_only or args.collect_dir):
        parser.error("hybrid training requires at least one student --collect-dir")
    if (args.workers < 1 or not args.devices or len(set(args.devices)) != len(args.devices)
            or any(device != "cpu" and not (device.startswith("cuda:") and device[5:].isdigit())
                   for device in args.devices)):
        parser.error("use positive --workers and distinct cpu or cuda:N devices")
    prior.stages._seeds(args.collect_seeds)
    prior.stages._seeds(args.eval_seeds, 2)
    if set(args.collect_seeds) & set(args.eval_seeds):
        parser.error("collection and evaluation seeds overlap")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "DOTNET_PROCESSOR_COUNT"):
        os.environ[name] = "1"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    workspace, out = args.workspace.resolve(), args.out.resolve()
    source = workspace / "runs/ironclad-main-v1"
    repo = workspace / "spirenet-v01150"
    student, teacher = (source / "ironclad" / name for name in prior.WEIGHTS["IRONCLAD"])
    settings = dict(repo=repo, host_config=repo / "py/configs/hosts/linux.toml", game_dir=repo / "host/game",
                    character="IRONCLAD", ascension=10, student=student, teacher=teacher,
                    ratings=source / "removal-ratings.json")
    protocol = {"format": softkl.FORMAT, "ascension": 10, "commit": runtime.SPIRENET_COMMIT,
                "game": runtime.GAME_SHA256, "checkpoints": {name: runtime.sha256(settings[name])
                                                            for name in ("student", "teacher", "ratings", "host_config")}}
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".softkl.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume and (out / "collect.manifest.json").exists():
            parser.error("collection already started, use --resume")
        from counterspire.distill import softkl_training

        student_pools = softkl_training.read_collections(
            [path.resolve() for path in args.collect_dir], protocol, args.collect_seeds + args.eval_seeds)
        if hybrid:
            protocol["rollout_policy"] = "teacher"
        collect(out, settings, protocol, args)
        if args.collect_only:
            return

        teacher_pool = softkl_training.read_collections([out], protocol, args.eval_seeds) if hybrid else None
        arms = softkl_training.train_all(out, settings, args.devices, args.resume,
                                         teacher_pool=teacher_pool, student_pools=student_pools)
        evaluate(out, settings, protocol, arms, args)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, prior.interrupt)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
