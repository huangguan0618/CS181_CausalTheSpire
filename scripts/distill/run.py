"""Run the Ironclad/Silent selective distillation experiment or a small smoke panel."""

import argparse
from contextlib import closing
from dataclasses import asdict
import fcntl
from functools import partial
import hashlib
import json
from multiprocessing.util import Finalize
import os
from pathlib import Path
from shutil import copyfile
import signal
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from counterspire.distill import parallel, runtime, stages, training


WEIGHTS = {
    "IRONCLAD": ("ironclad-4m-ema.pt", "IRONCLAD-s49r4-h18-v97070-ema.pt"),
    "SILENT": ("silent-19m-ema.pt", "SILENT-s59r4-h18-v244774-ema.pt"),
}


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def write_runs(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")


def save_policy(path, policy, extra, report):
    import torch

    with path.open("xb") as stream:
        torch.save({"format": 1, "ema": {k: v.detach().cpu() for k, v in policy.net.state_dict().items()},
                    "extra": extra, "counters": {"version": report["updates"]}}, stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "all", "migrate", "collect", "screen", "train", "eval", "summarize"))
    parser.add_argument("--workspace", required=True, type=Path, help="cluster spirenet-distill directory")
    parser.add_argument("--out", required=True, type=Path, help="run directory")
    parser.add_argument("--host-config", type=Path)
    parser.add_argument("--game-dir", type=Path, help="prepared game directory, not raw installation")
    parser.add_argument("--character", action="append", choices=stages.CHARACTERS)
    parser.add_argument("--device", default="cuda:0", help="single device (legacy option)")
    parser.add_argument("--devices", type=lambda value: value.split(","), help="worker devices, in round-robin order")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="continue an existing staged run")
    parser.add_argument("--ascension", type=int, choices=range(11), default=10)
    parser.add_argument("--collect-seeds", type=int, nargs="+", default=[1001])
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[2001, 2002])
    parser.add_argument("--max-nodes-per-seed", type=int, default=1)
    parser.add_argument("--max-decisions", type=int, default=10000)
    parser.add_argument("--only-losing-runs", action="store_true")
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--reuse-student-outcome", action="store_true")
    parser.add_argument("--verify-student-rate", type=float, default=0.05)
    parser.add_argument("--min-gain", type=float, default=0.0)
    parser.add_argument("--min-floor-gain", type=float, help="Stage C ablation for zero win gain")
    parser.add_argument("--min-ci", type=float)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--budget", type=int, default=1)
    parser.add_argument("--pool", action="append", help="completed run directory for Stage C; repeat to merge pools")
    parser.add_argument("--checkpoint-run", type=Path,
                        help="reuse migrated checkpoints and ratings from this run; train defaults to the first pool")
    parser.add_argument("--train-tag", help="save or evaluate a named training variant sharing train-cache.pt")
    parser.add_argument("--cache-all-samples", action="store_true",
                        help="replay the entire training pool once to cover future budget changes")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", "--lr", type=float, default=1e-5)
    parser.add_argument("--causal-kl", type=float, default=0.1)
    parser.add_argument("--analysis-seed", type=int, default=0)
    a = parser.parse_args()
    a.devices = ["cuda:0" if device == "cuda" else device for device in (a.devices or [a.device])]
    if a.workers < 1 or any(device != "cpu" and not (device.startswith("cuda:") and device[5:].isdigit())
                             for device in a.devices):
        parser.error("need positive --workers and devices of the form cpu or cuda:N")
    if a.resume and a.mode not in ("collect", "screen", "eval"):
        parser.error("--resume is supported for collect, screen, and eval")
    if a.pool and a.mode != "train":
        parser.error("--pool is supported for train")
    if a.checkpoint_run and a.mode not in ("collect", "train"):
        parser.error("--checkpoint-run is supported for collect and train")
    if a.train_tag and (a.mode not in ("train", "eval", "summarize") or not a.train_tag.isascii()
                        or not a.train_tag.replace("-", "").replace("_", "").isalnum()):
        parser.error("--train-tag needs a train, eval, or summarize mode and ASCII letters, digits, hyphens or underscores")
    if a.mode in ("screen", "all"):
        try:
            stages.validate_screen(a.pairs, a.bootstrap_samples, a.max_decisions, a.min_gain, a.min_ci, a.temperature,
                                   a.reuse_student_outcome, a.verify_student_rate)
        except ValueError as exc:
            parser.error(str(exc))
    if a.max_decisions < 1 or a.max_nodes_per_seed < 1:
        parser.error("collection and decision limits must be positive")
    roles = a.character or stages.CHARACTERS
    if len(roles) != len(set(roles)):
        parser.error("characters must be unique")
    if a.mode != "migrate":
        if len(set(a.eval_seeds)) != len(a.eval_seeds) or len(set(a.collect_seeds)) != len(a.collect_seeds):
            parser.error("seeds must be unique within each panel")
        if set(a.collect_seeds) & set(a.eval_seeds) and a.mode == "all":
            parser.error("collection and evaluation seeds must be disjoint")
        if a.mode in ("all", "eval") and len(a.eval_seeds) < 2:
            parser.error("paired evaluation needs at least two evaluation seeds")
        if any(not 0 <= seed < runtime.GAME_SEED_LIMIT for seed in a.collect_seeds + a.eval_seeds):
            parser.error("game seed outside the supported host range")
        if a.mode == "smoke" and not 2 <= len(a.eval_seeds) * len(roles) <= 5:
            parser.error("smoke mode must run 2 to 5 games total")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.setdefault("DOTNET_PROCESSOR_COUNT", "1")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=a.mode not in ("smoke", "all", "migrate"))
    with (a.out / ".distill.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"a distillation command is active in {a.out}")
        run(a, roles)


def prepare(a, repo, roles):
    runtime.check_game(a.game_dir)
    ratings = a.out / "removal-ratings.json"
    checkpoint_run = a.checkpoint_run or (Path(a.pool[0]) if a.pool else None)
    if checkpoint_run is not None:
        checkpoint_run = checkpoint_run.resolve()
    if checkpoint_run is not None and checkpoint_run != a.out:
        copy_run_artifact(checkpoint_run / ratings.name, ratings)
        for role in roles:
            out = a.out / role.lower()
            out.mkdir(exist_ok=True)
            for name in WEIGHTS[role]:
                copy_run_artifact(checkpoint_run / out.name / name, out / name)
            for name in ("student-migration.json", "teacher-migration.json"):
                if not (out / name).exists():
                    copy_run_artifact(checkpoint_run / out.name / name, out / name)
        return
    if not ratings.exists():
        with TemporaryDirectory(dir=a.out) as scratch:
            temporary = Path(scratch) / ratings.name
            runtime.prepare_removal_ratings(repo, a.host_config, temporary)
            temporary.replace(ratings)
    for role in roles:
        out = a.out / role.lower()
        out.mkdir(exist_ok=True)
        sources = [a.workspace / "weights" / name for name in WEIGHTS[role]]
        for source, label, tag in zip(sources, ("student", "teacher"), ("v1.1", "v2.2")):
            checkpoint, report = out / source.name, out / f"{label}-migration.json"
            if not (checkpoint.exists() and report.exists()):
                with TemporaryDirectory(dir=out) as scratch:
                    temporary = Path(scratch) / source.name
                    migration = runtime.migrate_checkpoint(repo, source, temporary, a.host_config,
                                                           source_tag=tag, ratings=ratings)
                    write_json(Path(scratch) / report.name, migration)
                    temporary.replace(checkpoint)
                    (Path(scratch) / report.name).replace(report)
            if a.mode == "migrate":
                break


def copy_run_artifact(source, destination):
    if destination.exists():
        if runtime.sha256(source) != runtime.sha256(destination):
            raise ValueError(f"{destination} differs from {source}; choose an output directory with matching assets")
        return
    with TemporaryDirectory(dir=destination.parent) as scratch:
        temporary = Path(scratch) / destination.name
        copyfile(source, temporary)
        temporary.replace(destination)


def load_runtime(settings, device, log_dir):
    sys.path.insert(0, str(settings["repo"] / "py"))
    runtime.configure_worker(device)
    return runtime.SpireRuntime(**settings, device=device, log_dir=log_dir)


def make_worker(settings, device, log_dir):
    mode, runtime_settings, options, arm_paths = settings
    rt = load_runtime(runtime_settings, device, log_dir)
    Finalize(None, rt.close, exitpriority=10)
    if mode == "collect":
        return partial(collect_one, rt, options)
    if mode == "screen":
        return partial(screen_one, rt, options)
    policies = {0: rt.student, **{arm: rt.load_arm(path) for arm, path in arm_paths.items()}}
    return partial(eval_one, rt, options, policies)


def collect_one(rt, options, seed):
    nodes, runs = stages.collect(rt, [seed], **options)
    return {"run": runs[0], "nodes": nodes}


def screen_one(rt, options, node):
    result, = stages.screen(rt, [node], **options)
    return result


def eval_one(rt, options, policies, seed):
    return {"seed": str(seed), "arms": {str(arm): stages.evaluate_policy(rt, seed, policy, **options)
                                      for arm, policy in policies.items()}}


def collection(out):
    if (out / "collect.manifest.json").exists():
        rows = parallel.read_stage(out, "collect")
        return [node for row in rows for node in row["nodes"]], [row["run"] for row in rows]
    return json.loads((out / "nodes.json").read_bytes()), [
        json.loads(line) for line in (out / "collection.jsonl").read_text().splitlines()]


def screening(out):
    if (out / "screen.manifest.json").exists():
        return parallel.read_stage(out, "screen")
    return json.loads((out / "screen.json").read_bytes())


def with_student_outcomes(nodes, runs):
    by_seed = {int(row["seed"]): row for row in runs}
    enriched = []
    for node in nodes:
        run = by_seed.get(node["seed"])
        if run is not None:
            outcome = {"student_win": run["win"], "student_floor": run["floor"]}
            if any(key in node and node[key] != value for key, value in outcome.items()):
                raise ValueError(f"conflicting student outcome for node {node['id']}")
            node = {**node, **outcome}
        enriched.append(node)
    return enriched


def training_pool(out, pools):
    nodes, scores, seeds = {}, {}, set()
    provenance = None
    for pool in pools:
        source = pool / out.name
        pool_nodes, runs = collection(source)
        seeds.update(int(row["seed"]) for row in runs)
        pool_nodes = with_student_outcomes(pool_nodes, runs)
        pool_ids = {node["id"] for node in pool_nodes}
        for node in pool_nodes:
            if provenance is None:
                provenance = node["provenance"]
            if node["provenance"] != provenance:
                raise ValueError(f"incompatible node provenance in {source}; collect with a shared --checkpoint-run")
            if nodes.setdefault(node["id"], node) != node:
                raise ValueError(f"conflicting collected node {node['id']} in {source}")
        for row in screening(source):
            key = row["id"]
            if key not in pool_ids:
                raise ValueError(f"unmatched screen node {key} in {source}")
            # Stage C applies its own thresholds across all inputs.
            score = {k: v for k, v in row.items() if k not in ("key", "eligible")}
            if scores.setdefault(key, score) != score:
                raise ValueError(f"conflicting screen node {key} in {source}")
    return list(nodes.values()), list(scores.values()), seeds


def trained_dir(out, tag):
    return out / (f"trained-{tag}" if tag else "trained")


def stage(a, out, mode, settings, tasks, options, *, arm_paths=None, inputs=None):
    protocol = {
        "role": settings["character"], "ascension": settings["ascension"], "options": options,
        "host_config": runtime.sha256(settings["host_config"]), "game": runtime.GAME_SHA256,
        "checkpoints": {name: runtime.sha256(settings[name]) for name in ("student", "teacher", "ratings")},
        "inputs": inputs,
    }
    parallel.run_stage(out, mode, tasks, protocol, resume=a.resume, workers=a.workers, devices=a.devices,
                       factory=make_worker, settings=(mode, settings, options, arm_paths))


def train(out, settings, cfg, device, pools, *, tag=None, cache_all_samples=False):
    trained = trained_dir(out, tag)
    if trained.exists():
        raise FileExistsError(trained)
    nodes, scored, seeds = training_pool(out, pools)
    with closing(load_runtime(settings, device, out)) as rt:
        policies, reports = training.train_arms(rt, nodes, scored, cfg, cache_path=out / "train-cache.pt",
                                                cache_all_samples=cache_all_samples)
    with TemporaryDirectory(dir=out) as scratch:
        ready = Path(scratch) / "trained"
        ready.mkdir()
        for arm in (1, 2, 3):
            save_policy(ready / f"arm-{arm}.pt", policies[arm], rt.student_extra, reports[arm])
        write_json(ready / "training.json", reports)
        write_json(ready / "training-inputs.json", {
            "pools": [str(pool) for pool in pools], "seeds": sorted(seeds), "config": asdict(cfg),
            "runtime": rt.provenance,
        })
        ready.rename(trained)


def evaluation_paths(out):
    paths = {arm: out / f"arm-{arm}.jsonl" for arm in range(len(stages.ARMS))}
    if (out / "eval.manifest.json").exists():
        rows = parallel.read_stage(out, "eval")
        for arm, path in paths.items():
            with TemporaryDirectory(dir=out) as scratch:
                temporary = Path(scratch) / path.name
                write_runs(temporary, (row["arms"][str(arm)] for row in rows))
                temporary.replace(path)
    return paths


def run(a, roles):
    repo = a.workspace.resolve() / "spirenet-v01150"
    sys.path.insert(0, str(repo / "py"))
    a.host_config = (a.host_config or repo / "py/configs/hosts/linux.toml").resolve()
    a.game_dir = (a.game_dir or repo / "host/game").resolve()

    if a.mode in ("smoke", "migrate", "all", "collect", "train"):
        os.environ["SPIREHOST_GAME_DIR"] = str(a.game_dir)
        os.environ["SPIREHOST_LOCALIZATION"] = str(a.game_dir / "fair-localization-eng.json")
        prepare(a, repo, roles)
    if a.mode == "migrate":
        return

    result = {}
    for role in roles:
        out = a.out / role.lower()
        eval_out = out / f"eval-{a.train_tag}" if a.train_tag else out
        student, teacher = (out / name for name in WEIGHTS[role])
        settings = dict(repo=repo, host_config=a.host_config, game_dir=a.game_dir, character=role,
                        ascension=a.ascension, student=student, teacher=teacher, ratings=a.out / "removal-ratings.json")
        if a.mode in ("smoke", "all", "train"):
            cfg = training.TrainConfig(a.budget, a.analysis_seed, a.epochs, a.batch_size, a.learning_rate,
                                       a.causal_kl, a.min_gain, a.min_floor_gain, a.min_ci)
        if a.mode in ("smoke", "all"):
            with closing(load_runtime(settings, a.devices[0], out)) as rt:
                write_json(out / "protocol.json", {"runtime": rt.provenance, "training": asdict(cfg),
                                                   "arguments": vars(a) | {k: str(v) for k, v in vars(a).items()
                                                                          if isinstance(v, Path)}})
                if a.mode == "smoke":
                    write_runs(out / "smoke.jsonl", stages.smoke(rt, a.eval_seeds, max_decisions=a.max_decisions))
                    continue
            del rt
        if a.mode in ("all", "collect"):
            options = {"max_nodes_per_seed": a.max_nodes_per_seed, "max_decisions": a.max_decisions}
            if a.only_losing_runs:
                options["only_losing_runs"] = True
            stage(a, out, "collect", settings, {str(seed): seed for seed in sorted(a.collect_seeds)},
                  options)
        if a.mode in ("all", "screen"):
            nodes, runs = collection(out)
            if a.mode == "all":
                write_json(out / "nodes.json", nodes)
                write_runs(out / "collection.jsonl", runs)
            options = {"pairs": a.pairs, "seed": a.analysis_seed, "bootstrap_samples": a.bootstrap_samples,
                       "max_decisions": a.max_decisions, "min_gain": a.min_gain, "min_ci": a.min_ci,
                       "temperature": a.temperature}
            if a.reuse_student_outcome or a.only_losing_runs:
                nodes = with_student_outcomes(nodes, runs)
            if a.only_losing_runs:
                nodes = [node for node in nodes if node.get("student_win") is not True]
                options["only_losing_runs"] = True
            if a.reuse_student_outcome:
                options.update(reuse_student_outcome=True, verify_student_rate=a.verify_student_rate)
            stage(a, out, "screen", settings, {node["id"]: node for node in nodes}, options,
                  inputs=hashlib.sha256(parallel.encode(nodes)).hexdigest())
            if a.mode == "all":
                write_json(out / "screen.json", screening(out))
        if a.mode in ("all", "train"):
            pools = [Path(pool).resolve() for pool in a.pool] if a.pool else [a.out]
            train(out, settings, cfg, a.devices[0], pools, tag=a.train_tag, cache_all_samples=a.cache_all_samples)
            if a.mode == "all":
                for artifact in (out / "trained").iterdir():
                    os.link(artifact, out / artifact.name)
        if a.mode in ("all", "eval"):
            trained = trained_dir(out, a.train_tag)
            if not trained.exists() and not a.train_tag:
                trained = out
            manifest = trained / "training-inputs.json"
            if manifest.exists():
                excluded = set(json.loads(manifest.read_bytes())["seeds"])
            else:
                _, runs = collection(out)
                excluded = {int(row["seed"]) for row in runs}
            if set(a.eval_seeds) & excluded:
                raise ValueError("evaluation seeds overlap the collection panel")
            paths = {arm: trained / f"arm-{arm}.pt" for arm in (1, 2, 3)}
            eval_out.mkdir(exist_ok=True)
            stage(a, eval_out, "eval", settings, {str(seed): seed for seed in sorted(a.eval_seeds)},
                  {"max_decisions": a.max_decisions}, arm_paths=paths,
                  inputs={arm: runtime.sha256(path) for arm, path in paths.items()})
            evaluation_paths(eval_out)
        if a.mode in ("all", "summarize"):
            result[role] = stages.summarize(evaluation_paths(eval_out), bootstrap_samples=a.bootstrap_samples,
                                            seed=a.analysis_seed)
    if result:
        write_json(a.out / (f"summary-{a.train_tag}.json" if a.train_tag else "summary.json"), result)


def interrupt(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
