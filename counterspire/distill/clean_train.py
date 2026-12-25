"""Clean KD training. All arms consume exactly the same immutable stage plan."""

from contextlib import contextmanager
from copy import copy, deepcopy
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import random
import struct
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import parallel, runtime, softkl, softkl_training

PROTOCOL = "clean-kd-v1"
CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs/clean-kd-v1.json"
ARMS = ("U", "V", "M", "P", "D")


def digest(value):
    return hashlib.sha256(parallel.encode(value)).hexdigest()


def derive_seed(start, purpose, ordinal=0):
    return int.from_bytes(hashlib.sha256(
        f"{PROTOCOL}|{start}|{purpose}|{ordinal}".encode("utf-8")).digest()[:4], "big")


def make_batch_plan(lengths, batch_size, epochs, start, panel):
    """Use the original shuffled length windows, with arm-independent epoch RNGs."""
    lengths = np.asarray(lengths)
    if lengths.ndim != 1 or not len(lengths) or min(lengths) <= 0:
        raise ValueError("a nonempty pool of positive token counts is required")
    if panel not in ("W", "G") or batch_size < 1 or epochs < 1:
        raise ValueError("invalid batch plan parameters")
    plan = []
    for epoch in range(epochs):
        seed = derive_seed(start, f"batch-{panel}", epoch)
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(lengths))
        batches = []
        window = batch_size * 16
        for offset in range(0, len(order), window):
            chunk = order[offset:offset + window]
            chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
            parts = [chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size)]
            batches.extend(parts[i].tolist() for i in rng.permutation(len(parts)))
        plan.append({"epoch": epoch, "seed": seed, "batches": batches})
    return plan


def validate_plan(plan, n, batch_size, epochs):
    if len(plan) != epochs:
        raise ValueError("wrong number of epochs in batch plan")
    for epoch, entry in enumerate(plan):
        batches = entry["batches"]
        if (entry["epoch"] != epoch or len(batches) != math.ceil(n / batch_size)
                or sorted(i for batch in batches for i in batch) != list(range(n))
                or sorted(map(len, batches)) != sorted([batch_size] * (n // batch_size)
                                                        + ([n % batch_size] if n % batch_size else []))):
            raise ValueError("batch plan must consume each position once per epoch with one retained tail")


class Dataset:
    """Adapt clean, seed-atomic packed shards to the pinned NumPy tokenizer."""

    def __init__(self, shards, labels=None):
        from spire.tokenize import SampleBlock

        self.shards = shards
        self.blocks = [softkl.unpack_block(shard["block"], SampleBlock) for shard in shards]
        self.tokens = np.concatenate([block.counts[:, 0] for block in self.blocks])
        self.offsets = np.cumsum([0] + [len(block) for block in self.blocks])
        self.labels = labels
        seeds = [str(shard["run"]["seed"]) for shard in shards]
        if len(set(seeds)) != len(seeds):
            raise ValueError("duplicate game seeds in training pool")
        if labels is not None and set(labels["rows"]) != set(seeds):
            raise ValueError("labels do not cover exactly the student pool")
        for shard, block in zip(shards, self.blocks, strict=True):
            if len(block) != shard["run"]["decisions"]:
                raise ValueError("packed block decision count mismatch")
            if labels is not None:
                rows = labels["rows"][str(shard["run"]["seed"])]
                validate_deltas(rows["delta"], rows["permuted"],
                                shard["teacher_actions"], shard["student_actions"])

    def __len__(self):
        return len(self.tokens)

    def batch(self, ids, policy):
        from spire.tokenize import batch_to

        blocks = np.searchsorted(self.offsets[1:], ids, side="right")
        locals_ = ids - self.offsets[blocks]
        locations = list(zip(blocks.tolist(), locals_.tolist(), strict=True))
        samples = [self.blocks[b][i] for b, i in locations]
        host = policy.tokenizer.collate(samples)
        teacher = torch.full(host["act_mask"].shape, -torch.inf, dtype=torch.float32)
        legal = torch.zeros_like(teacher, dtype=torch.bool)
        value, a_t, a_0, delta, permuted = [], [], [], [], []
        for row, (sample, (b, i)) in enumerate(zip(samples, locations, strict=True)):
            shard = self.shards[b]
            n = sample.n_actions
            teacher[row, :n] = shard["teacher"][i, :n]
            legal[row, :n] = shard["legal"][i, :n]
            if shard["legal"][i, n:].any():
                raise ValueError("legal action missing from collated sample")
            value.append(shard["teacher_values"][i])
            a_t.append(shard["teacher_actions"][i])
            a_0.append(shard["student_actions"][i])
            if self.labels is not None:
                label = self.labels["rows"][str(shard["run"]["seed"])]
                delta.append(label["delta"][i])
                permuted.append(label["permuted"][i])
        target = {"teacher": teacher, "legal": legal, "teacher_values": torch.stack(value),
                  "aT": torch.stack(a_t), "a0": torch.stack(a_0),
                  "delta": torch.stack(delta) if delta else torch.full((len(ids),), torch.nan),
                  "permuted": torch.stack(permuted) if permuted else torch.full((len(ids),), torch.nan)}
        return batch_to(host, policy.device), {k: v.to(policy.device) for k, v in target.items()}


def validate_deltas(delta, permuted, a_t, a_0):
    if (delta.dtype != torch.float32 or permuted.dtype != torch.float32
            or delta.shape != a_t.shape or permuted.shape != delta.shape
            or not torch.equal(delta.isnan(), permuted.isnan())
            or delta.isinf().any() or permuted.isinf().any()):
        raise ValueError("invalid signed or permuted pair labels")
    valid = delta.isfinite()
    if (not torch.equal(delta[valid].abs(), permuted[valid].abs())
            or (delta[valid].abs() > 1).any() or (a_t[valid] == a_0[valid]).any()):
        raise ValueError("pair support or magnitude differs")


def loss_components(outputs, target, arm):
    """KL on full legal support, with exactly one configured auxiliary loss."""
    if arm not in ARMS:
        raise ValueError(f"unknown clean KD arm {arm}")
    logits, teacher, legal = outputs["logits"], target["teacher"], target["legal"]
    if (logits.dtype != torch.float32 or teacher.dtype != torch.float32 or legal.dtype != torch.bool
            or logits.shape != teacher.shape or teacher.shape != legal.shape or not legal.any(1).all()
            or not torch.equal(logits.isfinite(), legal) or not torch.equal(teacher.isfinite(), legal)
            or not (logits[~legal] == -torch.inf).all() or not (teacher[~legal] == -torch.inf).all()):
        raise ValueError("FP32 logits or legal-action support mismatch")
    kl = softkl.kl_rows(logits, teacher, legal).mean()
    value = logits.new_zeros(())
    pair = logits.new_zeros(())
    if arm == "V":
        prediction = outputs["value"].reshape(-1)
        observed = target["teacher_values"].reshape(-1)
        if (prediction.dtype != torch.float32 or observed.dtype != torch.float32
                or prediction.shape != (len(logits),) or prediction.shape != observed.shape
                or not prediction.isfinite().all() or not observed.isfinite().all()):
            raise ValueError("invalid native value supervision")
        value = F.mse_loss(prediction, observed)
    if arm in ("M", "P", "D"):
        delta = target["permuted"] if arm == "P" else target["delta"]
        if arm == "M":
            delta = delta.abs()
        valid = delta.isfinite() & (delta != 0)
        a_t, a_0 = target["aT"], target["a0"]
        if a_t.dtype != torch.long or a_0.dtype != torch.long or delta.dtype != torch.float32:
            raise ValueError("invalid pair dtype")
        rows = torch.where(valid)[0]
        t, s = a_t[rows], a_0[rows]
        if (delta.isinf().any() or (delta[rows].abs() > 1).any()
                or (t < 0).any() or (s < 0).any() or (t >= logits.shape[1]).any()
                or (s >= logits.shape[1]).any() or (t == s).any()
                or not legal[rows, t].all() or not legal[rows, s].all()):
            raise ValueError("invalid pair action or effect")
        gap = logits[rows, t] - logits[rows, s]
        pair = (delta[rows].abs() * F.softplus(-delta[rows].sign() * gap)).sum() / len(logits)
    return {"kl": kl, "value_mse": value, "pair": pair, "objective": kl + value + pair}


def _tensor_digest(tensor):
    tensor = tensor.detach().cpu().contiguous()
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def _rng_state(device):
    np_state = np.random.get_state()
    return {"torch": torch.random.get_rng_state(), "python": random.getstate(),
            "numpy": [np_state[0], np_state[1].tolist(), *np_state[2:]],
            "cuda": torch.cuda.get_rng_state(device) if str(device).startswith("cuda") else None}


def _restore_rng(state, device):
    torch.random.set_rng_state(state["torch"])
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), *n[2:]))
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


@contextmanager
def deterministic(device):
    old = _rng_state(device)
    algorithms = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    precision = torch.get_float32_matmul_precision()
    tf32_matmul = torch.backends.cuda.matmul.allow_tf32
    tf32_cudnn = torch.backends.cudnn.allow_tf32
    benchmark = torch.backends.cudnn.benchmark
    try:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        yield
    finally:
        _restore_rng(old, device)
        torch.use_deterministic_algorithms(algorithms, warn_only=warn_only)
        torch.set_float32_matmul_precision(precision)
        torch.backends.cuda.matmul.allow_tf32 = tf32_matmul
        torch.backends.cudnn.allow_tf32 = tf32_cudnn
        torch.backends.cudnn.benchmark = benchmark


def _environment(device):
    gpu = str(device).startswith("cuda")
    return {"device": str(device), "torch": str(torch.__version__), "numpy": np.__version__,
            "cpu_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if gpu else None,
            "gpu": torch.cuda.get_device_name(device) if gpu else None,
            "cublas": os.getenv("CUBLAS_WORKSPACE_CONFIG") if gpu else None}


def collection_device(policy):
    """Identify the actual policy tensor placement and execution hardware."""
    devices = {p.device for p in policy.net.parameters()}
    if len(devices) != 1:
        raise ValueError("collection policy requires a single actual parameter device")
    actual = devices.pop()
    declared = torch.device(policy.device)
    if (actual.type not in ("cpu", "cuda") or actual.type != declared.type
            or (declared.index is not None and actual.index != declared.index)):
        raise ValueError("collection policy declared and actual devices differ")
    info = _environment(actual)
    info["machine"] = platform.machine()
    info["cpu_capability"] = torch.backends.cpu.get_cpu_capability()
    if actual.type == "cuda":
        properties = torch.cuda.get_device_properties(actual)
        info["gpu_capability"] = list(torch.cuda.get_device_capability(actual))
        info["gpu_total_memory"] = properties.total_memory
        info["gpu_uuid"] = str(properties.uuid) if getattr(properties, "uuid", None) is not None else None
    return {"device": str(actual), "device_provenance": info}


def validate_collection_device(source):
    """Require one recorded, internally compatible device identity in formal shards."""
    try:
        actual = torch.device(source["device"])
        info, lock = source["device_provenance"], source["environment_lock"]
        if (source["device"] != str(actual) or info["device"] != source["device"]
                or info["torch"] != lock["torch"] or info["numpy"] != lock["numpy"]
                or info["machine"] != lock["machine"] or not info["cpu_capability"]
                or type(info["cpu_threads"]) is not int or info["cpu_threads"] <= 0
                or type(info["interop_threads"]) is not int or info["interop_threads"] <= 0):
            raise ValueError("collection device and environment lock differ")
        if actual.type == "cpu":
            if actual.index is not None or any(info[key] is not None for key in ("gpu", "cudnn", "cublas")):
                raise ValueError("CPU collection has incompatible GPU provenance")
        elif actual.type == "cuda":
            if (actual.index is None or lock["torch"].endswith("+cpu")
                    or not info["gpu"] or not info["cuda"] or not info["gpu_capability"]
                    or info["cublas"] not in (":4096:8", ":16:8")
                    or info["cublas"] != lock["environment_variables"]["CUBLAS_WORKSPACE_CONFIG"]
                    or type(info["gpu_total_memory"]) is not int or info["gpu_total_memory"] <= 0
                    or "gpu_uuid" not in info):
                raise ValueError("GPU collection lacks deterministic device provenance")
        else:
            raise ValueError("unsupported collection device")
    except (KeyError, TypeError, RuntimeError, AttributeError) as error:
        raise ValueError("missing or invalid collection device provenance") from error


def _manifest(path, payload, resume):
    if path.exists():
        if not resume:
            raise FileExistsError(f"training already started at {path}; use resume=True")
        if parallel.encode(json.loads(path.read_bytes())) != parallel.encode(payload):
            raise ValueError(f"training identity changed: {path}")
    else:
        parallel.write_manifest(path, payload)


def _first_batch(policy, data, ids):
    with torch.enable_grad(), torch.autocast(device_type=torch.device(policy.device).type, enabled=False):
        host, target = data.batch(np.asarray(ids), policy)
        outputs = policy.net(host)
        kl = loss_components(outputs, target, "U")["kl"]
    return {"logits_sha256": _tensor_digest(outputs["logits"]), "kl": kl.item(), "indices": ids}


def _save_final(path, ema, extra, report, parent):
    from .clean_model import tensor_sha256

    tensors = {k: v.detach().cpu() for k, v in ema.module.state_dict().items()}
    report = {**report, "tensor_sha256": tensor_sha256(tensors)}
    counters = {"version": parent["version"] + report["updates"],
                "updates": parent["updates"] + report["updates"],
                "samples_seen": parent["samples_seen"] + report["samples_seen"]}
    softkl.atomic_save(path, {"format": 1, "ema": tensors, "extra": extra,
                              "counters": counters, "report": report})
    return report | {"checkpoint_sha256": runtime.sha256(path)}


def run_stage(policy, extra, parent_counters, data, plan, out_dir, *, stage, arms,
              config, identity, resume=False, checkpoint_every=100, max_steps=None):
    """Train or resume fixture/authorized inputs. A budgeted call may stop at a committed cursor.

    Public production callers must use train_warm/train_arms, which gate before calling this engine.
    """
    if checkpoint_every < 1 or (max_steps is not None and max_steps < 1):
        raise ValueError("invalid checkpoint/step budget")
    if (stage == "warm" and tuple(arms) != ("U",)) or (stage == "distill" and tuple(arms) != ARMS):
        raise ValueError("wrong arms for stage")
    if stage not in ("warm", "distill"):
        raise ValueError("unknown stage")
    epochs = config["warm_start"]["epochs"] if stage == "warm" else config["distillation"]["epochs"]
    opt = config["optimizer"]
    validate_plan(plan, len(data), opt["batch_size"], epochs)
    steps = sum(len(e["batches"]) for e in plan)
    parent = policy.net.eval()
    if any(p.dtype != torch.float32 or not p.isfinite().all() for p in parent.parameters()):
        raise ValueError("starting model parameters must be finite FP32")
    from .clean_model import tensor_sha256

    details = {"protocol": PROTOCOL, "stage": stage, "identity": identity, "config": config,
               "parent_tensor_sha256": tensor_sha256(parent.state_dict()), "parent_counters": parent_counters,
               "environment": _environment(policy.device), "plan_sha256": digest(plan), "arms": list(arms)}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _manifest(out / "manifest.json", details, resume)
    _manifest(out / "batch-plan.json", plan, resume)
    with deterministic(policy.device):
        first = _first_batch(policy, data, plan[0]["batches"][0])
        _manifest(out / "first-batch.json", first, resume)
        paths = {}
        for arm in arms:
            path = out / ("S0.pt" if stage == "warm" else f"{arm}.pt")
            state_path = path.with_suffix(".resume.pt")
            report_path = path.with_suffix(".json")
            run_identity = digest({"stage": details, "arm": arm, "first": first})
            if report_path.exists():
                report = json.loads(report_path.read_bytes())
                if (report["identity"] != run_identity or not path.is_file()
                        or runtime.sha256(path) != report["checkpoint_sha256"]):
                    raise ValueError("completed arm checkpoint or identity changed")
                paths[arm] = path
                continue
            if path.exists() and not state_path.exists():
                raise ValueError("uncommitted final checkpoint with no recoverable state")
            peer = copy(policy)
            peer.net = deepcopy(policy.net).eval()
            peer.net.requires_grad_(True)
            actual_first = _first_batch(peer, data, plan[0]["batches"][0])
            if actual_first != first:
                raise ValueError("arm does not share the exact starting logits and KL")
            optimizer = torch.optim.AdamW(peer.net.parameters(), lr=opt["lr"], betas=tuple(opt["betas"]),
                                          eps=opt["eps"], weight_decay=opt["weight_decay"], foreach=False, fused=False)
            scheduler = softkl_training.build_scheduler(optimizer, steps, opt | {"same_observation": True})
            ema = softkl_training.make_ema(peer.net, opt["ema_decay"])
            ema.update_parameters(peer.net)
            cursor, history, totals, first_loss, seen, elapsed = 0, [], {}, None, 0, 0.0
            if state_path.exists():
                if not resume:
                    raise FileExistsError(state_path)
                state = torch.load(state_path, map_location="cpu", weights_only=True)
                if state["identity"] != run_identity:
                    raise ValueError("resume identity changed")
                peer.net.load_state_dict(state["model"])
                ema.load_state_dict(state["ema"])
                optimizer.load_state_dict(state["optimizer"])
                scheduler.load_state_dict(state["scheduler"])
                cursor, history, totals, first_loss, seen, elapsed = (state[k] for k in (
                    "cursor", "history", "totals", "first_loss", "samples_seen", "seconds"))
                _restore_rng(state["rng"], policy.device)
                if not 0 <= cursor <= steps or int(ema.n_averaged) != cursor + 1:
                    raise ValueError("invalid resume cursor/EMA count")
            else:
                seed = derive_seed(identity["start"], f"train-{stage}")
                random.seed(seed)
                np.random.seed(seed)
                torch.random.default_generator.manual_seed(seed)
                if str(policy.device).startswith("cuda"):
                    with torch.cuda.device(policy.device):
                        torch.cuda.manual_seed(seed)
            tick = time.monotonic()
            executed = 0
            flat = [(e["epoch"], j, len(e["batches"]), ids) for e in plan for j, ids in enumerate(e["batches"])]
            for epoch, j, count, ids in flat[cursor:]:
                optimizer.zero_grad(set_to_none=True)
                host, target = data.batch(np.asarray(ids), peer)
                with torch.autocast(device_type=torch.device(policy.device).type, enabled=False):
                    losses = loss_components(peer.net(host), target, arm)
                if not all(t.isfinite().item() for t in losses.values()):
                    raise ValueError("nonfinite training loss")
                values = {k: v.item() for k, v in losses.items()}
                lr = optimizer.param_groups[0]["lr"]
                losses["objective"].backward()
                grad = torch.nn.utils.clip_grad_norm_(peer.net.parameters(), opt["max_grad_norm"], error_if_nonfinite=True)
                optimizer.step()
                ema.update_parameters(peer.net)
                scheduler.step()
                cursor += 1
                seen += len(ids)
                executed += 1
                if first_loss is None:
                    first_loss = values | {"grad_norm": grad.item(), "lr": lr}
                    if first_loss["kl"] != first["kl"]:
                        raise ValueError("student KL differs between first batch probe and update")
                for key, value in values.items():
                    totals[key] = totals.get(key, 0.0) + value * len(ids)
                totals["grad_norm"] = totals.get("grad_norm", 0.0) + grad.item()
                if j + 1 == count:
                    history.append({"epoch": epoch + 1, "updates": cursor, "samples_seen": seen,
                                    "last_lr": lr, "mean_grad_norm": totals.pop("grad_norm") / count,
                                    **{k: v / len(data) for k, v in totals.items()}})
                    totals = {}
                stop = max_steps is not None and executed >= max_steps
                if cursor % checkpoint_every == 0 or j + 1 == count or stop:
                    elapsed += time.monotonic() - tick
                    softkl.atomic_save(state_path, {"identity": run_identity, "model": peer.net.state_dict(),
                        "ema": ema.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "cursor": cursor, "history": history, "totals": totals, "first_loss": first_loss,
                        "samples_seen": seen, "rng": _rng_state(policy.device), "seconds": elapsed})
                    tick = time.monotonic()
                if stop and cursor < steps:
                    return paths
            report = {"protocol": PROTOCOL, "identity": run_identity, "stage": "S0" if stage == "warm" else arm,
                      "init_seed": identity["start"], "qa": identity.get("qa", False),
                      "config_sha256": digest(config), "parent_sha256": identity.get("parent_sha256"),
                      "parameters": sum(p.numel() for p in peer.net.parameters()),
                      "updates": cursor, "samples_seen": seen, "history": history,
                      "first_batch": first, "first_loss": first_loss, "train_seconds": elapsed,
                      "plan_sha256": details["plan_sha256"], "stage_identity": digest(details)}
            report = _save_final(path, ema, extra, report, parent_counters)
            parallel.write_manifest(report_path, report)
            paths[arm] = path
            state_path.unlink(missing_ok=True)
            if max_steps is not None:
                break
        return paths


def _negative_gap_metrics(policy, data, plan, paths):
    """Measure actual EMA gap changes on the same G negative-effect nodes."""
    counts = {arm: {"lowered": 0, "sum_change": 0.0} for arm in ("U", "D")}
    total = 0
    u, d = (deepcopy(policy.net).eval() for _ in (0, 1))
    for arm, net in (("U", u), ("D", d)):
        net.load_state_dict(torch.load(paths[arm], map_location="cpu", weights_only=True)["ema"])
    with deterministic(policy.device), torch.no_grad():
        for ids in plan[0]["batches"]:
            host, targets = data.batch(np.asarray(ids), policy)
            rows = torch.where(targets["delta"].isfinite() & (targets["delta"] < 0))[0]
            if not len(rows):
                continue
            total += len(rows)
            a_t, a_0 = targets["aT"][rows], targets["a0"][rows]
            start = policy.net(host)["logits"]
            initial = start[rows, a_t] - start[rows, a_0]
            for arm, net in (("U", u), ("D", d)):
                score = net(host)["logits"]
                if not torch.equal(score.isfinite(), targets["legal"]):
                    raise ValueError("EMA diagnostic support mismatch")
                change = score[rows, a_t] - score[rows, a_0] - initial
                counts[arm]["lowered"] += int((change < 0).sum())
                counts[arm]["sum_change"] += float(change.sum())
    report = {"negative_positions": total}
    for arm, result in counts.items():
        report[arm] = result | {"lowered_fraction": result["lowered"] / total if total else None,
                                "mean_gap_change": result["sum_change"] / total if total else None}
    report["D_minus_U_lowered_fraction"] = ((counts["D"]["lowered"] - counts["U"]["lowered"]) / total
                                             if total else None)
    return report


def read_pool(paths, *, expected_seeds, panel, start, config, expected_actor=None):
    """Bound peak RAM from the actual uncompressed archives; release raw frames once checked."""
    from .clean_data import read_shard
    from .clean_model import environment_digest

    paths = [Path(p) for p in paths]
    if len(paths) != len(expected_seeds) or len(set(p.resolve() for p in paths)) != len(paths):
        raise ValueError("training requires exactly one shard per registered game")
    # The gzip footer records the uncompressed archive size (modulo 4 GiB per archive).
    sizes = []
    for path in paths:
        with path.open("rb") as stream:
            stream.seek(-4, os.SEEK_END)
            sizes.append(struct.unpack("<I", stream.read(4))[0])
    if Path("/proc/meminfo").exists():
        line = next(s for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:"))
        available = int(line.split()[1]) * 1024
        if 2 * sum(sizes) + max(sizes, default=0) + 1_000_000_000 > available:
            raise MemoryError("available host RAM insufficient for the worst-case full clean training pool")
    shards = []
    expected_source = None
    for i, (seed, path) in enumerate(zip(expected_seeds, paths, strict=True)):
        shard = read_shard(path)
        source = shard["identity"]
        validate_collection_device(source)
        if expected_source is None:
            expected_source = source
        expected_rng = None if panel == "W" else derive_seed(start, f"pair-{panel}", i)
        if (source != expected_source or int(shard["run"]["seed"]) != seed or source["panel"] != panel
                or shard["decision_cap"] != config["environment"]["decision_cap"]
                or shard["pair_seed"] != expected_rng
                or source["teacher_sha256"] != config["teacher"]["ema_sha256"]
                or (expected_actor is not None and source["student_sha256"] != expected_actor)
                or "environment_lock" not in source
                or environment_digest(source["environment_lock"]) != config["preregistration"]["environment_lock"]):
            raise ValueError("training shard mismatches registered seed, cap, panel, RNG, actor, device or environment")
        # All raw frames, prefix and action identities were checked by read_shard.
        # Training/label fitting uses only packed samples, row targets and paired endpoints.
        shard.pop("positions", None)
        shard.pop("student", None)
        shards.append(shard)
    return shards


def _load_inputs(config, assets, parent_path, paths, start, stage, device, w_actor_path=None):
    from .clean_gate import authorize, load_authorized_plan
    from .clean_model import load_student

    panel = "W" if stage == "warm" else "G"
    plan = load_authorized_plan(config)
    seeds = plan["panels"][panel]
    authorize(config, stage=stage, start=start, seeds=seeds, assets=assets)
    parent_path = Path(parent_path)
    parent_sha = runtime.sha256(parent_path)
    checkpoint = torch.load(parent_path, map_location="cpu", weights_only=True)
    expected_stage = "Sinit" if stage == "warm" else "S0"
    if (checkpoint["report"]["stage"] != expected_stage or checkpoint["report"]["init_seed"] != start
            or checkpoint["report"]["protocol"] != PROTOCOL or checkpoint["report"].get("qa") is not False
            or checkpoint["report"].get("config_sha256") != digest(config)):
        raise ValueError("wrong clean KD stage/start checkpoint")
    actor_sha = parent_sha
    if stage == "warm" and start != plan["starts"][0]:
        if w_actor_path is None:
            raise ValueError("shared teacher pool requires the first registered Sinit checkpoint identity")
        original = torch.load(w_actor_path, map_location="cpu", weights_only=True)["report"]
        if (original.get("qa") is not False or original.get("stage") != "Sinit"
                or original.get("init_seed") != plan["starts"][0] or original.get("config_sha256") != digest(config)):
            raise ValueError("shared W has wrong tagging student lineage")
        actor_sha = runtime.sha256(w_actor_path)
    shards = read_pool(paths, expected_seeds=seeds, panel=panel, start=start, config=config,
                       expected_actor=actor_sha)
    if str(device).startswith("cuda") and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise ValueError("CUDA deterministic workspace config required before environment lock")
    policy, extra = load_student(assets, parent_path, device=device)
    identity = {"start": start, "parent_sha256": parent_sha, "source": shards[0]["identity"],
                "shards": [[seed, s["sha256"]] for seed, s in zip(seeds, shards, strict=True)]}
    return policy, extra, checkpoint["counters"], identity, shards


def train_warm(assets, init_path, w_paths, out_dir, *, start, config=None, device="cpu", resume=False, w_actor_path=None):
    """Authorized W -> last EMA S0, pure KL. No dependence on W's tagging student."""
    config = json.loads(CONFIG_PATH.read_bytes()) if config is None else config
    policy, extra, parent, identity, shards = _load_inputs(config, assets, init_path, w_paths, start, "warm", device, w_actor_path)
    data = Dataset(shards)
    plan = make_batch_plan(data.tokens, config["optimizer"]["batch_size"], config["warm_start"]["epochs"], start, "W")
    return run_stage(policy, extra, parent, data, plan, out_dir, stage="warm", arms=("U",),
                     config=config, identity=identity, resume=resume)["U"]


def train_arms(assets, s0_path, g_paths, labels, out_dir, *, start, config=None, device="cpu", resume=False):
    """Authorized G -> five last EMAs, with exact lineage and one shared batch plan."""
    from .clean_data import build_labels

    config = json.loads(CONFIG_PATH.read_bytes()) if config is None else config
    policy, extra, parent, identity, shards = _load_inputs(config, assets, s0_path, g_paths, start, "distill", device)
    expected = build_labels(shards, fold_seed=derive_seed(start, "fold-G"), permutation_seed=derive_seed(start, "permute-G"))
    if labels is not None:
        if (labels.get("source_sha256") != expected["source_sha256"]
                or labels.get("identity") != expected["identity"] or labels["rows"].keys() != expected["rows"].keys()):
            raise ValueError("supplied labels do not belong to exact G shards")
        for seed, rows in expected["rows"].items():
            for key in ("delta", "permuted"):
                if not torch.allclose(labels["rows"][seed][key], rows[key], rtol=0, atol=0, equal_nan=True):
                    raise ValueError("supplied labels differ from deterministic clean KD labels")
    labels = expected
    identity["labels"] = {seed: {k: _tensor_digest(v) for k, v in row.items() if torch.is_tensor(v)}
                          for seed, row in labels["rows"].items()}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    label_path = out / "labels.pt"
    if label_path.exists():
        saved = torch.load(label_path, weights_only=True, map_location="cpu")
        if saved["identity"] != labels["identity"] or saved["source_sha256"] != labels["source_sha256"]:
            raise ValueError("saved labels identity changed")
        for seed, row in labels["rows"].items():
            for key in ("delta", "permuted"):
                if not torch.allclose(saved["rows"][seed][key], row[key], rtol=0, atol=0, equal_nan=True):
                    raise ValueError("saved labels changed")
    else:
        softkl.atomic_save(label_path, labels)
    data = Dataset(shards, labels)
    plan = make_batch_plan(data.tokens, config["optimizer"]["batch_size"], config["distillation"]["epochs"], start, "G")
    paths = run_stage(policy, extra, parent, data, plan, out, stage="distill", arms=ARMS,
                      config=config, identity=identity, resume=resume)
    metrics = _negative_gap_metrics(policy, data, plan, paths)
    parallel.write_manifest(out / "negative-gap.json", metrics)
    return paths
