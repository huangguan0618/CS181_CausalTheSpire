"""Initialize and train the same-observation Ironclad student."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from functools import partial
import hashlib
import json
import multiprocessing
import os

import torch

from . import parallel, runtime, softkl, softkl_training, stages


STUDENT_WIDTHS = {"d_model": 160, "n_layers": 4, "n_heads": 8, "d_ff": 640}
PANEL = tuple(range(20001, 20301))


def validate_seeds(teacher, dagger, evaluation):
    teacher, dagger, evaluation = (set(stages._seeds(seeds, minimum))
                                   for seeds, minimum in ((teacher, 0), (dagger, 1), (evaluation, 2)))
    if max(teacher | dagger | evaluation) >= runtime.GAME_SEED_LIMIT:
        raise ValueError("seeds exceed the host seed codec range")
    if (teacher & dagger or (teacher | dagger) & (evaluation | set(PANEL))):
        raise ValueError("teacher, DAgger and evaluation seeds must be disjoint, including 20001..20300")


def student_extra(teacher_extra):
    extra = deepcopy(teacher_extra)
    extra["model_config"].update(STUDENT_WIDTHS)
    return extra


def initialize(path, settings, seed, teacher_hash):
    from spire.evalpanel import load_catalog, load_policy_net
    from spire.host import real_host_spec
    from spire.model import SpireNet

    runtime.check_game(settings["game_dir"])
    os.environ["SPIREHOST_LOCALIZATION"] = str(settings["game_dir"] / "fair-localization-eng.json")
    spec = real_host_spec(settings["host_config"])
    teacher, tokenizer, _, extra = load_policy_net(
        settings["teacher"], device="cpu", vocab_path=spec.vocab, catalog_path=spec.catalog)
    if extra["game_version"] != runtime.GAME_VERSION:
        raise ValueError("initialization requires a v0.115.0 teacher")
    student_config = replace(teacher.config, **STUDENT_WIDTHS)
    catalog = load_catalog(str(spec.catalog), tokenizer.vocab)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        student = SpireNet(tokenizer.layout, student_config, catalog)
    count = sum(p.numel() for p in student.parameters())
    if not 3_800_000 <= count <= 4_500_000:
        raise ValueError(f"student parameter count outside target: {count}")
    report = {"seed": seed, "teacher_sha256": teacher_hash, "student_parameters": count,
              "teacher_parameters": sum(p.numel() for p in teacher.parameters()),
              "teacher_model_config": extra["model_config"], "student_model_config": student_extra(extra)["model_config"],
              "vocab_hash": extra["vocab_hash"], "catalog_hash": extra["catalog_hash"]}
    softkl.atomic_save(path, {"format": 1, "ema": student.state_dict(), "extra": student_extra(extra),
                              "counters": {"version": 0, "updates": 0, "samples_seen": 0}, "report": report})
    return report


def validate_base_checkpoint(settings, log_dir):
    from scripts.distill.run import load_runtime

    path = settings["student"]
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != 1:
        raise ValueError(f"{path}: expected a format-1 SpireNet checkpoint")
    del checkpoint
    with closing(load_runtime(settings, "cpu", log_dir)) as rt:
        config = rt.student_extra["model_config"]
        if any(config.get(name) != value for name, value in STUDENT_WIDTHS.items()):
            raise ValueError(f"{path}: expected the Direction A 4M model configuration")
        parameters = list(rt.student.net.parameters())
        count = sum(parameter.numel() for parameter in parameters)
        if not 3_800_000 <= count <= 4_500_000 or not all(p.isfinite().all() for p in parameters):
            raise ValueError(f"{path}: invalid 4M model parameters")


def committed_shards(directory, rows, expected_keys):
    paths = set()
    for key, row in rows.items():
        path = (directory / row["shard"]).resolve()
        if (key not in expected_keys or row["seed"] != key or not path.is_relative_to(directory.resolve())
                or path in paths or not path.is_file() or path.stat().st_size != row["bytes"]
                or runtime.sha256(path) != row["sha256"]):
            raise ValueError(f"invalid committed shard {path}")
        paths.add(path)
    return paths


def read_replay_pools(directories, protocol, excluded_seeds):
    seen = set(excluded_seeds) | set(PANEL)
    pools = {}
    for directory in directories:
        manifest_path = directory / "collect.manifest.json"
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw)
        actual = dict(manifest["protocol"])
        rollout = actual.pop("rollout_policy", None)
        actor = actual.pop("actor_student_sha256", None)
        if manifest["version"] != 1 or rollout not in ("teacher", "student") or not actor or actual != protocol:
            raise ValueError(f"incompatible same-observation collection protocol in {directory}")
        keys = manifest["keys"]
        rows = parallel.read_journal(directory / "collect.jsonl")
        if not keys or len(keys) != len(rows) or set(keys) != rows.keys():
            raise ValueError(f"incomplete replay pool in {directory}")
        seeds = stages._seeds(int(key) for key in keys)
        if any(str(seed) != key or seed >= runtime.GAME_SEED_LIMIT for seed, key in zip(seeds, keys)):
            raise ValueError(f"invalid replay seed in {directory}")
        if overlap := seen.intersection(seeds):
            raise ValueError(f"overlapping replay seed {min(overlap)} in {directory}")
        committed_shards(directory, rows, rows.keys())
        seen.update(seeds)
        pools[directory] = (hashlib.sha256(raw).hexdigest(), [rows[key] for key in keys])
    return pools


def collection_inputs(pools):
    return [{"directory": str(directory), "manifest_sha256": digest,
             "shards": [row["sha256"] for row in rows]}
            for directory, (digest, rows) in pools.items()]


def require_manifest(path, expected, resume):
    if path.exists():
        if not resume:
            raise FileExistsError(f"{path} already exists, use --resume")
        if parallel.encode(json.loads(path.read_bytes())) != parallel.encode(expected):
            raise ValueError(f"inputs or parameters changed in {path}")
    else:
        parallel.write_manifest(path, expected)


def completed_checkpoint(path, identity):
    report = path.with_suffix(".json")
    if not report.exists():
        return False
    data = json.loads(report.read_bytes())
    if (data["identity"] != identity or not path.is_file()
            or runtime.sha256(path) != data["checkpoint_sha256"]):
        raise ValueError(f"completed checkpoint differs from its manifest: {path}")
    return True


def train(out, settings, collection, arms, config, devices, resume, *, replay_pools=None):
    rows = parallel.read_stage(collection, "collect")
    collection_sha256 = runtime.sha256(collection / "collect.manifest.json")
    pools = {**(replay_pools or {}), collection: (collection_sha256, rows)}
    sources = [(directory, row) for directory, (_, rows) in pools.items() for row in rows]
    trained = out / "trained"
    trained.mkdir(exist_ok=True)
    manifest = {"config": config, "base_sha256": runtime.sha256(settings["student"]),
                "collection_sha256": collection_sha256,
                "shards": [row["sha256"] for row in rows], "arms": list(arms)}
    if replay_pools:
        manifest["collections"] = collection_inputs(pools)
    identity = hashlib.sha256(parallel.encode(manifest)).hexdigest()
    require_manifest(trained / ("warm-start.json" if arms == (0,) else "dagger.json"), manifest, resume)
    paths = {arm: trained / f"arm-{arm}.pt" for arm in arms}
    pending = [arm for arm, path in paths.items() if not completed_checkpoint(path, identity)]
    run_group = partial(softkl_training._train_group, out, settings,
                        identity=identity, resume=resume, hybrid=False, config=config)
    count = min(len(pending), len(devices))
    if count == 1:
        run_group(dict.fromkeys(pending, sources), devices[0])
    elif count:
        with ProcessPoolExecutor(count, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [pool.submit(run_group, dict.fromkeys(pending[i::count], sources), device)
                    for i, device in enumerate(devices[:count])]
            for job in jobs:
                job.result()
    return paths
