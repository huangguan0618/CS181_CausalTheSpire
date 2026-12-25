"""Offline Soft-KL training from encoded trajectories."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import hashlib
import json
import math
import multiprocessing
import os
import sys
from time import monotonic

import numpy as np
import torch

from . import parallel, runtime, softkl


CONFIG = {"epochs": 3, "batch_size": 128, "lr": 2e-4, "temperature": 1.0, "seed": 2401}
HYBRID_CONFIG = {**CONFIG, "epochs": 6, "batch_size": 256, "min_lr": 1e-5,
                 "warmup_steps": 200, "ema_decay": 0.995}


def leverage(kl, values, macro, disagree):
    """Bound the effect of extreme KL and rescale cross-model value differences."""
    cap = max(1e-6, float(np.quantile(kl, 0.99)))
    divergence = np.log1p(np.minimum(kl, cap)) / np.log1p(cap)
    gap = np.abs(values[:, 0] - values[:, 1])
    finite = np.isfinite(gap)
    gap_cap = max(1e-6, float(np.quantile(gap[finite], 0.95))) if finite.any() else 1.0
    value = np.where(finite, np.minimum(gap / gap_cap, 1), 0)
    return (0.60 * divergence + 0.20 * value + 0.15 * macro + 0.05 * disagree).astype(np.float32)


def select_indices(kl, values, macro, disagree, seed):
    n = len(kl)
    budget = 3 * n // 10
    if budget < 1:
        raise ValueError("too few decisions for the 30% arms")
    rng = np.random.default_rng(seed)
    score = leverage(kl, values, macro, disagree)
    random = rng.choice(n, size=budget, replace=False)
    shuffled = rng.permutation(n)
    consensus = shuffled[~disagree[shuffled] & (kl[shuffled] <= np.median(kl))]
    anchor_count = min(len(consensus), round(0.225 * budget))
    anchors = consensus[:anchor_count]
    available = np.ones(n, dtype=bool)
    available[anchors] = False
    candidates = shuffled[available[shuffled]]
    order = np.argsort(-score[candidates], kind="stable")
    selected = np.concatenate((anchors, candidates[order[:budget - anchor_count]]))
    all_rows = np.arange(n)
    return {1: random, 2: selected, 3: all_rows, 4: all_rows}, 0.5 + 2 * score, anchor_count


def hybrid_weights(kl, macro, act, disagree):
    cap = max(1e-6, float(np.quantile(kl, 0.99)))
    divergence = np.log1p(np.clip(kl, 0, cap)) / np.log1p(cap)
    # SpireHost's ACT_INDEX starts at zero.
    bonus = 1.2 * divergence + 0.4 * macro + 0.4 * (macro & (act == 0))
    consensus = ~disagree & (kl <= np.median(kl))
    return (1.0 + np.where(consensus, 0.0, bonus)).astype(np.float32)


def read_collections(directories, protocol, excluded_seeds):
    """Read complete, compatible pools in CLI order and reject overlaps."""
    seen = {str(seed) for seed in excluded_seeds}
    pools = {}
    for directory in directories:
        actual = json.loads((directory / "collect.manifest.json").read_bytes())["protocol"]
        expected = dict(protocol)
        rollout = expected.pop("rollout_policy", "student")
        if actual.get("rollout_policy", "student") != rollout or {
            key: value for key, value in actual.items() if key != "rollout_policy"
        } != expected:
            raise ValueError(f"incompatible collection protocol in {directory}")
        rows = parallel.read_stage(directory, "collect")
        if not rows:
            raise ValueError(f"empty collection in {directory}")
        for row in rows:
            if row["seed"] != row["key"] or row["seed"] in seen:
                raise ValueError(f"invalid or overlapping seed {row['seed']} in {directory}")
            seen.add(row["seed"])
            path = directory / row["shard"]
            if not path.is_file() or path.stat().st_size != row["bytes"]:
                raise ValueError(f"missing or incomplete committed shard {path}")
        pools[directory] = rows
    return pools


def build_scheduler(optimizer, steps, config):
    if "warmup_steps" not in config:
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=steps, eta_min=config["lr"] * 0.2)

    warmup = min(config["warmup_steps"], steps - 1 if config.get("same_observation") else steps // 10)
    minimum = config["min_lr"] / config["lr"]

    def factor(step):
        if step < warmup:
            return minimum + (1 - minimum) * step / warmup
        progress = (step - warmup) / max(1, steps - warmup - 1)
        return minimum + (1 - minimum) * (1 + math.cos(math.pi * min(progress, 1))) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def make_ema(net, decay):
    return torch.optim.swa_utils.AveragedModel(
        net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(decay))


class Dataset:
    def __init__(self, sources, config, *, hybrid=False, warm_start=False):
        from spire.tokenize import SampleBlock

        self.batch_size = config["batch_size"]
        self.same_observation = config.get("same_observation", False)
        self.blocks, counts = [], []
        names = ("kl_t_s", "macro", "act", "is_disagree") if hybrid else ("kl_t_s", "values", "macro", "is_disagree")
        metadata = {name: [] for name in names}
        self.targets, self.legal = [], []
        for directory, row in sources:
            data = softkl.load_shard(directory / row["shard"])
            if data["run"]["seed"] != row["seed"] or data["run"]["decisions"] != row["decisions"]:
                raise ValueError(f"seed mismatch for {row['shard']}")
            block = softkl.unpack_block(data["block"], SampleBlock)
            legal = data["legal"]
            self.blocks.append(block)
            counts.append(block.counts[:, 0])
            if self.same_observation:
                if not torch.equal(data["teacher"].isfinite(), legal):
                    raise ValueError(f"teacher support differs from stored support in {row['shard']}")
                self.targets.append(data["teacher"].numpy())
            else:
                self.targets.append(softkl.target_logits(data["teacher"], data["teacher_raw"], legal).numpy())
            self.legal.append(legal.numpy())
            for name, entries in metadata.items():
                entries.append(data["meta"][name].numpy())
        self.tokens = np.concatenate(counts)
        self.offsets = np.cumsum([0] + [len(block) for block in self.blocks])
        arrays = [np.concatenate(entries) for entries in metadata.values()]
        if "cf_trial" in config:
            from .cf_weights import weights
            if hybrid or warm_start or not self.same_observation:
                raise ValueError("CF trial requires the fixed same-observation student")
            self.trial_weights = weights(arrays, config["cf_trial"])
            self.options = dict.fromkeys(self.trial_weights, np.arange(len(self.tokens)))
            self.anchors = 0
        elif warm_start:
            self.options, self.weights, self.anchors = {0: np.arange(len(self.tokens))}, None, 0
        elif hybrid:
            self.options = {arm: np.arange(len(self.tokens)) for arm in (1, 2, 3)}
            self.weights, self.anchors = hybrid_weights(*arrays), 0
        else:
            self.options, self.weights, self.anchors = select_indices(*arrays, config["seed"])
        self.indexed = None
        if config.get("fast_train", os.getenv("SPIRE_FAST_TRAIN") == "1"):
            from .train_cache import pack
            self.indexed = pack(self.blocks)
            if self.indexed is not None:
                self.blocks.clear()  # indexed block owns independent storage
            print(f"indexed training collation={self.indexed is not None}", flush=True)
        self.validation = np.random.default_rng(config["seed"] + 1).choice(
            len(self.tokens), min(4096, len(self.tokens)), replace=False)

    def batches(self, indices, tokenizer, rng):
        order = rng.permutation(indices)
        batch_size = self.batch_size
        # Sort within shuffled windows to bound padding while retaining one common update budget.
        window = batch_size * 16
        for start in range(0, len(order), window):
            chunk = order[start:start + window]
            chunk = chunk[np.argsort(self.tokens[chunk], kind="stable")]
            batches = [chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size)]
            for index in rng.permutation(len(batches)):
                yield batches[index]

    def batch(self, indices, policy):
        blocks = np.searchsorted(self.offsets[1:], indices, side="right")
        local = indices - self.offsets[blocks]
        locations = list(zip(blocks.tolist(), local.tolist(), strict=True))
        if self.indexed is None:
            samples = [self.blocks[b][i] for b, i in locations]
            host_batch = policy.tokenizer.collate(samples)
            sizes = [s.n_actions for s in samples]
        else:
            host_batch, sizes = self.indexed.collate(indices, policy.tokenizer)
        shape = host_batch["act_mask"].shape
        targets = np.full(shape, -np.inf, dtype=np.float32)
        legal = np.zeros(shape, dtype=bool)
        for row, (n, (b, i)) in enumerate(zip(sizes, locations, strict=True)):
            targets[row, :n] = self.targets[b][i, :n]
            legal[row, :n] = self.legal[b][i, :n]
        from spire.tokenize import batch_to

        return (batch_to(host_batch, policy.device), torch.from_numpy(targets).to(policy.device),
                torch.from_numpy(legal).to(policy.device))


def _train_epoch(policy, data, indices, weights, rng, temperature, optimizer=None, scheduler=None, ema=None):
    totals = torch.zeros(3, device=policy.device)
    for ids in data.batches(indices, policy.tokenizer, rng):
        batch, target, legal = data.batch(ids, policy)
        weight = None if weights is None else torch.from_numpy(weights[ids]).to(policy.device)
        with torch.set_grad_enabled(optimizer is not None):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=policy.device.startswith("cuda")):
                logits = policy.net(batch)["logits"]
            if data.same_observation and not torch.equal(logits.isfinite(), legal):
                raise ValueError("training policy support differs from stored support")
            # Keep every saved legal row even when policy masks or padding are present.
            rows = softkl.kl_rows(logits, target, legal, temperature)
            loss = softkl.soft_loss(rows, weight)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.net.parameters(), 1.0)
            optimizer.step()
            if ema is not None:
                ema.update_parameters(policy.net)
            scheduler.step()
        with torch.no_grad():
            totals[0] += rows.sum()
            totals[1] += (rows * weight).sum() if weight is not None else rows.sum()
            totals[2] += weight.sum() if weight is not None else len(ids)
    overall, numerator, denominator = totals.tolist()
    if not math.isfinite(overall) or not math.isfinite(numerator):
        raise ValueError("non-finite Soft-KL")
    return {"kl": overall / len(indices), "objective": numerator / denominator}


def _train_group(out, settings, sources_by_arm, device, identity, resume, hybrid, *, config=None):
    from scripts.distill.run import load_runtime

    trained = out / "trained"
    config = config or (HYBRID_CONFIG if hybrid else CONFIG)
    same_observation = config.get("same_observation", False)
    with closing(load_runtime(settings, device, trained)) as rt:
        if device.startswith("cuda:"):
            torch.use_deterministic_algorithms(False)
            torch.set_float32_matmul_precision("high")
        data = None
        previous_sources = None
        for arm, sources in sources_by_arm.items():
            if sources != previous_sources:
                data = Dataset(sources, config, hybrid=hybrid, warm_start=arm == 0)
                previous_sources = sources
            started = monotonic()
            policy = rt.load_arm(settings["student"])
            net = policy.net.eval()
            indices = data.options[arm]
            if "cf_trial" in config:
                weights = data.trial_weights[arm]
            else:
                weights = data.weights if arm == (3 if hybrid else 4) else None
            steps = math.ceil(len(indices) / config["batch_size"])
            optimizer = torch.optim.AdamW(net.parameters(), lr=config["lr"], fused=device.startswith("cuda:"))
            scheduler = build_scheduler(optimizer, steps * config["epochs"], config)
            ema = make_ema(net, config["ema_decay"]) if hybrid or same_observation else None
            if ema is not None:
                ema.update_parameters(net)
            eval_net = ema.module if ema is not None else net
            eval_policy = rt.with_net(eval_net)
            state_path = trained / f"arm-{arm}.resume.pt"
            final_path = trained / f"arm-{arm}.pt"
            history = []
            if resume and state_path.exists():
                state = torch.load(state_path, map_location="cpu", weights_only=True)
                if state["identity"] != identity:
                    raise ValueError(f"training inputs changed for Arm {arm}")
                net.load_state_dict(state["net"] if ema is not None else state["ema"])
                if ema is not None:
                    ema.load_state_dict(state["ema"])
                optimizer.load_state_dict(state["optimizer"])
                scheduler.load_state_dict(state["scheduler"])
                history = state["history"]
            for epoch in range(len(history), config["epochs"]):
                tick = monotonic()
                train = _train_epoch(policy, data, indices, weights,
                                     np.random.default_rng(config["seed"] + epoch), config["temperature"],
                                     optimizer, scheduler, ema)
                validation = _train_epoch(eval_policy, data, data.validation, None,
                                          np.random.default_rng(config["seed"]), config["temperature"])
                report = {"epoch": epoch + 1, "train": train, "validation_panel": validation,
                          "seconds": monotonic() - tick}
                history.append(report)
                state = {"identity": identity, "ema": net.state_dict(), "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(), "history": history}
                if ema is not None:
                    state.update(net=net.state_dict(), ema=ema.state_dict())
                softkl.atomic_save(state_path, state)
                print(f"train arm={arm} device={device} steps={steps} {report}", flush=True)
            report = {"identity": identity, "samples": len(indices), "updates": steps * len(history),
                      "anchors": data.anchors if not hybrid and arm == 2 else 0, "history": history,
                      "validation_scope": "fixed in-panel sample", "seconds_this_launch": monotonic() - started}
            counters = {"version": report["updates"]}
            if same_observation:
                counters.update(updates=report["updates"], samples_seen=len(indices) * len(history))
            softkl.atomic_save(final_path, {"format": 1, "ema": eval_net.state_dict(), "extra": rt.student_extra,
                                           "counters": counters, "report": report})
            if same_observation:
                report["checkpoint_sha256"] = runtime.sha256(final_path)
            parallel.write_manifest(trained / f"arm-{arm}.json", report)
            state_path.unlink(missing_ok=True)


def train_all(out, settings, devices, resume, *, teacher_pool=None, student_pools=None):
    hybrid = teacher_pool is not None
    config = HYBRID_CONFIG if hybrid else CONFIG
    if hybrid:
        pools = teacher_pool | student_pools
        sources = [(directory, row) for directory, rows in pools.items() for row in rows]
        teacher_sources = [(directory, row) for directory, rows in teacher_pool.items() for row in rows]
        arm_sources = {2: sources, 3: sources, 1: teacher_sources}
        inputs = [(str(directory), rows) for directory, rows in pools.items()]
    else:
        inputs = parallel.read_stage(out, "collect")
        sources = [(out, row) for row in inputs]
        arm_sources = dict.fromkeys((3, 4, 1, 2), sources)
    trained = out / "trained"
    trained.mkdir(exist_ok=True)
    identity = hashlib.sha256(parallel.encode([
        softkl.FORMAT, config, inputs, runtime.sha256(settings["student"]),
    ])).hexdigest()
    manifest = trained / "manifest.json"
    training_protocol = {"identity": identity, "config": config, "decisions": sum(row["decisions"] for _, row in sources)}
    if hybrid:
        training_protocol["pools"] = [{"directory": str(directory), "games": len(rows),
                                       "decisions": sum(row["decisions"] for row in rows)}
                                      for directory, rows in pools.items()]
    if manifest.exists() and manifest.read_bytes().strip() != parallel.encode(training_protocol):
        raise ValueError("training inputs or parameters changed")
    parallel.write_manifest(manifest, training_protocol)
    paths = {arm: trained / f"arm-{arm}.pt" for arm in sorted(arm_sources)}
    pending = [arm for arm in arm_sources
               if not (paths[arm].exists() and paths[arm].with_suffix(".json").exists())]
    count = min(len(devices), len(pending))
    if count:
        print(f"training arms={pending} devices={devices[:count]} {training_protocol}", flush=True)
        with ProcessPoolExecutor(count, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [pool.submit(_train_group, out, settings,
                                {arm: arm_sources[arm] for arm in pending[i::count]}, device, identity, resume, hybrid)
                    for i, device in enumerate(devices[:count])]
            for job in jobs:
                job.result()
    return paths
