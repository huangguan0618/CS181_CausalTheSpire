"""Run same-observation Ironclad teacher warm-start and four DAgger arms."""

import argparse
import fcntl
from functools import partial
import json
from multiprocessing.util import Finalize
import os
from pathlib import Path
import signal
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from counterspire.distill import parallel, runtime, sameobs, softkl, softkl_training
from scripts.distill import run as prior
from scripts.distill import run_softkl


def collect_worker(settings, device, log_dir):
    runtime_settings, rollout_policy = settings
    rt = prior.load_runtime(runtime_settings, device, log_dir)
    Finalize(None, rt.close, exitpriority=10)
    return partial(softkl.collect_one, rt, log_dir, 10000,
                   rollout_policy=rollout_policy, same_observation=True)


def collect(out, settings, protocol, seeds, rollout_policy, args):
    out.mkdir(exist_ok=True)
    protocol = {**protocol, "rollout_policy": rollout_policy, "actor_student_sha256": runtime.sha256(settings["student"])}
    # Validate the manifest before repairing or removing any partial outputs.
    tasks = {str(seed): seed for seed in seeds}
    manifest = out / "collect.manifest.json"
    journal = out / "collect.jsonl"
    if journal.exists() and not manifest.exists():
        raise ValueError(f"missing collection manifest in {out}")
    sameobs.require_manifest(manifest, {"version": 1, "keys": list(tasks), "protocol": protocol}, args.resume)
    rows = parallel.read_journal(journal, repair=args.resume)
    committed = sameobs.committed_shards(out, rows, tasks)
    for path in out.glob("collect/worker-*/seed-*.*"):
        if path.resolve() not in committed and path.suffix in (".pt", ".tmp"):
            path.unlink()
    parallel.run_stage(out, "collect", tasks, protocol, resume=True, workers=args.workers,
                       devices=args.devices, factory=collect_worker, settings=(settings, rollout_policy))


def timed(name, function, *args, **kwargs):
    started = monotonic()
    result = function(*args, **kwargs)
    print(f"stage={name} wall_seconds={monotonic() - started:.2f}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--devices", type=lambda value: value.split(","), default=["cuda:0"])
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--teacher-seeds", type=int, nargs="+", default=list(range(40001, 40201)))
    parser.add_argument("--dagger-seeds", type=int, nargs="+", default=list(range(41001, 41601)))
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=list(sameobs.PANEL))
    parser.add_argument("--base-checkpoint", type=Path, help="reuse a same-observation 4M EMA as arm 0 and skip warm-start")
    parser.add_argument("--replay-pool", type=Path, action="append", default=[],
                        help="include a completed same-observation collection in DAgger training (repeatable)")
    parser.add_argument("--warm-epochs", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2401)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (min(args.workers, args.epochs, args.batch_size) < 1 or args.warmup_steps < 0
            or (args.base_checkpoint is None and args.warm_epochs < 1)
            or not 0 < args.lr < float("inf") or not 0 <= args.ema_decay < 1
            or not 0 <= args.seed < 2**32
            or len(set(args.devices)) != len(args.devices)
            or any(d != "cpu" and not (d.startswith("cuda:") and d[5:].isdigit()) for d in args.devices)):
        parser.error("invalid device or training configuration")
    teacher_seeds = [] if args.base_checkpoint else args.teacher_seeds
    try:
        sameobs.validate_seeds(teacher_seeds, args.dagger_seeds, args.eval_seeds)
    except ValueError as exc:
        parser.error(str(exc))
    config = {**softkl_training.CONFIG, "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
              "min_lr": args.lr * 0.05, "ema_decay": args.ema_decay, "warmup_steps": args.warmup_steps,
              "seed": args.seed, "same_observation": True}
    warm = {**config, "epochs": args.warm_epochs}
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    workspace, out = args.workspace.resolve(), args.out.resolve()
    repo, source = workspace / "spirenet-v01150", workspace / "runs/ironclad-main-v1"
    sys.path.insert(0, str(repo / "py"))
    base_path = args.base_checkpoint.resolve(strict=True) if args.base_checkpoint else None
    initial = base_path or out / "initialized.pt"
    settings = dict(repo=repo, host_config=repo / "py/configs/hosts/linux.toml", game_dir=repo / "host/game",
                    character="IRONCLAD", ascension=10, student=initial,
                    teacher=source / "ironclad" / prior.WEIGHTS["IRONCLAD"][1],
                    ratings=source / "removal-ratings.json", same_observation=True)
    protocol = {"format": 1, "shard_format": softkl.FORMAT, "ascension": 10, "character": "IRONCLAD",
                "commit": runtime.SPIRENET_COMMIT, "game": runtime.GAME_SHA256, "same_observation": True,
                "checkpoints": {name: runtime.sha256(settings[name]) for name in ("teacher", "ratings", "host_config")}}
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".sameobs.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        teacher_out, dagger_out = out / "warm-start", out / "dagger"
        replay_dirs = [path.resolve() for path in args.replay_pool]
        if any(directory in (teacher_out, dagger_out) for directory in replay_dirs):
            parser.error("replay pools must use different directories from the current collections")
        replay = sameobs.read_replay_pools(replay_dirs, protocol, teacher_seeds + args.dagger_seeds + args.eval_seeds)
        manifest = {"protocol": protocol, "widths": sameobs.STUDENT_WIDTHS,
                    "teacher_seeds": teacher_seeds, "dagger_seeds": args.dagger_seeds,
                    "eval_seeds": args.eval_seeds, "warm": warm if base_path is None else None, "dagger": config}
        if replay:
            manifest["replay_pools"] = sameobs.collection_inputs(replay)
        if base_path is not None:
            if base_path in {out / "trained" / f"arm-{arm}.pt" for arm in range(1, 5)}:
                parser.error("base checkpoint would be overwritten by DAgger training")
            manifest["base_checkpoint"] = {"path": str(base_path), "sha256": runtime.sha256(base_path)}
        if base_path is not None:
            sameobs.validate_base_checkpoint(settings, out)
        sameobs.require_manifest(out / "run.manifest.json", manifest, args.resume)
        preflight = partial(softkl.disk_preflight, out, teacher_seeds, dagger_seeds=args.dagger_seeds)
        preflight()
        if base_path is not None:
            base = {0: base_path}
        else:
            report_path = initial.with_suffix(".json")
            if report_path.exists():
                report = json.loads(report_path.read_bytes())
                if runtime.sha256(initial) != report["checkpoint_sha256"]:
                    raise ValueError("initialized checkpoint differs from its manifest")
            else:
                report = sameobs.initialize(initial, settings, args.seed, protocol["checkpoints"]["teacher"])
                report["checkpoint_sha256"] = runtime.sha256(initial)
                parallel.write_manifest(report_path, report)
            print(json.dumps(report, sort_keys=True), flush=True)
            timed("teacher_collection", collect, teacher_out, settings, protocol, teacher_seeds, "teacher", args)
            preflight()
            base = timed("warm_start", sameobs.train, out, settings, teacher_out, (0,), warm, args.devices, args.resume)
        settings = {**settings, "student": base[0]}
        timed("dagger_collection", collect, dagger_out, settings, protocol, args.dagger_seeds, "student", args)
        preflight()
        arms = timed("dagger_training", sameobs.train, out, settings, dagger_out, (1, 2, 3, 4), config,
                     args.devices, args.resume, replay_pools=replay)
        args.rollout_policy = "student"
        timed("evaluation", run_softkl.evaluate, out, settings, protocol, base | arms, args)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, prior.interrupt)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
