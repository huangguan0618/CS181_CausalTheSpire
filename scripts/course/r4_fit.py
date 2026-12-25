"""Replay historical R4 Soft-KL with matched Signed auxiliary supervision."""

import argparse
from contextlib import closing, contextmanager
from copy import deepcopy
from hashlib import sha256
from itertools import islice
import math
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from counterspire.distill import parallel, runtime, sameobs, softkl, softkl_training as historical
from scripts.course import check_causal, formal_fit
from scripts.course.expand_play import require_manifest
from scripts.course.next_play import locked

ARMS = {"R4USigned": 3, "R4WSigned": 4, "R4WEarlySigned": 4}
POOLS = ("sameobs-4m-full/warm-start", "sameobs-4m-full/dagger",
         "sameobs-4m-r2-full/dagger", "sameobs-4m-r3-full/dagger", "sameobs-4m-r4-full/dagger")
R4 = Path("runs/sameobs-4m-r4-full")
SOURCE = Path("runs/course-causal-1224")
DAGGER_IDENTITY = "4b8496a6408238979d69436ae0ac22166e8758ce2adbaf8fafcaf0ef15a71bfe"
PARENT_SHA = check_causal.COHORTS["R3"][0]
SAMPLES_PER_EPOCH = 1_721_292
UPDATES = 26_896
AUX_BATCHES_PER_EPOCH = 60
emit = formal_fit.emit


def historical_inputs(workspace):
    """Recover the exact manifest and preserve each collection's declared row order."""
    dagger = check_causal.read_json(workspace / R4 / "trained/dagger.json")
    if sha256(parallel.encode(dagger)).hexdigest() != DAGGER_IDENTITY:
        raise ValueError("R4 dagger.json differs from the historical training manifest")
    if dagger["base_sha256"] != PARENT_SHA:
        raise ValueError("historical training base differs from the R3 causal cohort")
    config = dagger["config"]
    sources, seen = [], set()
    for pool, frozen in zip(POOLS, dagger["collections"], strict=True):
        directory = workspace / "runs" / pool
        manifest = directory / "collect.manifest.json"
        if (not Path(frozen["directory"]).as_posix().endswith("/runs/" + pool)
                or runtime.sha256(manifest) != frozen["manifest_sha256"]):
            raise ValueError(f"historical collection manifest mismatch: {directory}")
        rows = parallel.read_stage(directory, "collect")
        if [row["sha256"] for row in rows] != frozen["shards"]:
            raise ValueError(f"historical shard order or hashes changed: {directory}")
        if pool == POOLS[-1] and (frozen["shards"] != dagger["shards"]
                                 or frozen["manifest_sha256"] != dagger["collection_sha256"]):
            raise ValueError("latest R4 collection does not match dagger.json")
        journal = dict((row["key"], row) for row in rows)
        if len(journal) != len(rows) or seen.intersection(journal):
            raise ValueError(f"historical rollout seeds reused: {directory}")
        sameobs.committed_shards(directory, journal, journal.keys())
        seen.update(journal)
        sources.extend((directory, row) for row in rows)
        emit("pool_verified", pool=pool, games=len(rows), samples=sum(row["decisions"] for row in rows))
    samples = sum(row["decisions"] for _, row in sources)
    steps = math.ceil(samples / config["batch_size"])
    if samples != SAMPLES_PER_EPOCH or steps * config["epochs"] != UPDATES:
        raise ValueError("historical R4 sample or update budget changed")
    return config, sources, steps


def auxiliary_slots(arm, steps, epochs):
    """Place each batch at its stratum midpoint and evaluate alpha at the exact midpoint."""
    count = AUX_BATCHES_PER_EPOCH
    total = count * epochs
    slots = {}
    for index in range(total):
        epoch, within = divmod(index, count)
        update = epoch * steps + (2 * within + 1) * steps // (2 * count) + 1
        midpoint = (index + 0.5) / total
        alpha = 4.0 * max(0.0, 1.0 - 2.0 * midpoint) if arm == "R4WEarlySigned" else 1.0
        slots[update] = (index, alpha)
    if len(slots) != total or not math.isclose(sum(alpha for _, alpha in slots.values()), total):
        raise ValueError("auxiliary schedule does not have the fixed count and exposure")
    return slots


@contextmanager
def formal_precision():
    precision = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.backends.cudnn.allow_tf32 = cudnn_tf32


def load_auxiliary(rt, workspace, steps, config, arm):
    from spire.tokenize import SampleBlock

    data, sources, provenance, _ = formal_fit.load_cohort(workspace / SOURCE, "R3", SampleBlock)
    rows, samples = zip(*data, strict=True)
    plan = formal_fit.batch_plan(len(rows))
    frozen = workspace / "runs/course-r4signed-1224/refs/formal-R3.json"
    if runtime.sha256(frozen) != "cc07d9b2504f965a99dfd3c141aab47a0e5fe07ebf8d0439198d17c97225a911":
        raise ValueError("unexpected auxiliary manifest")
    ref = check_causal.read_json(frozen)
    if (sources != ref["source_games"] or [row["id"] for row in rows] != ref["nodes"]
            or plan != ref["batch_plan"] or provenance != ref["source_provenance"]):
        raise ValueError("R3 auxiliary observations or shuffle differ from the frozen cohort")
    slots = auxiliary_slots(arm, steps, config["epochs"])
    if len(rows) != 1920 or len(plan) != len(slots) or any(len(batch) != 32 for batch in plan):
        raise ValueError("R3 auxiliary cohort differs from the 1920-node Signed protocol")
    parent = rt.student
    parent.net.eval().requires_grad_(False)
    rt.teacher.net.eval().requires_grad_(False)
    for key in ("vocab_hash", "catalog_hash", "reset_flags", "teacher_reset_flags", "removal_ratings_sha256"):
        if rt.provenance[key] != provenance[key]:
            raise ValueError(f"R3 loaded policy differs from causal provenance: {key}")
    with formal_precision():
        formal_fit.validate_policies(parent, rt.teacher.net, data)
    labels = formal_fit.targets(rows, plan, "Signed")
    batches = {update: ([samples[i] for i in plan[index]], labels[index], alpha)
               for update, (index, alpha) in slots.items()}
    manifest = dict(source_games=sources, source_provenance=provenance, nodes=[row["id"] for row in rows],
                    plan=plan, labels=labels, schedule=[[update, alpha] for update, (_, alpha) in slots.items()],
                    anchor=1.0, ce_denominator=32)
    return batches, manifest


def update(policy, data, ids, weights, config, optimizer, scheduler, ema, parent=None, auxiliary=None):
    batch, target, legal = data.batch(ids, policy)
    weight = None if weights is None else torch.from_numpy(weights[ids]).to(policy.device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=policy.device.startswith("cuda")):
        logits = policy.net(batch)["logits"]
    if not torch.equal(logits.isfinite(), legal):
        raise ValueError("training policy support differs from stored support")
    rows = softkl.kl_rows(logits, target, legal, config["temperature"])
    loss = softkl.soft_loss(rows, weight)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    aux_loss = None
    if auxiliary is not None:
        samples, labels, alpha = auxiliary
        if alpha:
            with formal_precision():
                auxiliary_batch = parent.batch(samples)
                with torch.no_grad():
                    target_logits = parent.net(auxiliary_batch)["logits"]
                labels = torch.tensor(labels, dtype=torch.long, device=policy.device)
                aux_loss = formal_fit.loss(policy.net(auxiliary_batch)["logits"], target_logits, labels, 32)
                (alpha * aux_loss).backward()
    torch.nn.utils.clip_grad_norm_(policy.net.parameters(), 1.0)
    optimizer.step()
    ema.update_parameters(policy.net)
    scheduler.step()
    return loss.detach(), None if aux_loss is None else aux_loss.detach()


def make_training(rt, config):
    policy = rt.with_net(deepcopy(rt.student.net))
    net = policy.net.eval().requires_grad_(True)
    optimizer = torch.optim.AdamW(net.parameters(), lr=config["lr"], fused=policy.device.startswith("cuda"))
    scheduler = historical.build_scheduler(optimizer, UPDATES, config)
    ema = historical.make_ema(net, config["ema_decay"])
    ema.update_parameters(net)
    return policy, optimizer, scheduler, ema


def parity(rt, data, config, count):
    class Prefix:
        def __getattr__(self, name):
            return getattr(data, name)

        def batches(self, indices, tokenizer, rng):
            return islice(data.batches(indices, tokenizer, rng), count)

    for arm in (3, 4):
        reference, optimizer, scheduler, ema = make_training(rt, config)
        candidate, new_optimizer, new_scheduler, new_ema = make_training(rt, config)
        weights = data.weights if arm == 4 else None
        indices = data.options[arm]
        rng = lambda: np.random.default_rng(config["seed"])
        historical._train_epoch(reference, Prefix(), indices, weights, rng(), config["temperature"],
                                optimizer, scheduler, ema)
        for ids in Prefix().batches(indices, candidate.tokenizer, rng()):
            update(candidate, data, ids, weights, config, new_optimizer, new_scheduler, new_ema)
        maximum = 0.0
        exact = True
        for old, new in ((reference.net.state_dict(), candidate.net.state_dict()),
                         (ema.state_dict(), new_ema.state_dict())):
            if old.keys() != new.keys():
                raise ValueError("zero-auxiliary parity state keys differ")
            for key in old:
                exact &= torch.equal(old[key], new[key])
                torch.testing.assert_close(old[key], new[key], atol=1e-5, rtol=1e-4, msg=f"parity: {key}")
                if old[key].is_floating_point():
                    maximum = max(maximum, (old[key] - new[key]).abs().max().item())
        if scheduler.state_dict() != new_scheduler.state_dict():
            raise ValueError("zero-auxiliary parity scheduler state differs")
        emit("zero_aux_parity", historical_arm=arm, updates=count, exact=exact, max_abs_diff=maximum)


def fit(args, rt, data, config, steps, batches, expected, resume_path):
    arm = args.arm
    policy, optimizer, scheduler, ema = make_training(rt, config)
    net = policy.net
    weights = data.weights if ARMS[arm] == 4 else None
    indices = data.options[ARMS[arm]]
    if len(indices) != SAMPLES_PER_EPOCH:
        raise ValueError("historical dataset did not include the entire R4 replay")
    done = samples_seen = 0
    history = []
    cuda = args.device.startswith("cuda")
    if resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        if state["identity"] != expected["identity"]:
            raise ValueError("resume inputs changed")
        net.load_state_dict(state["net"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        done, samples_seen, history = state["updates"], state["samples_seen"], state["history"]
        torch.set_rng_state(state["rng_cpu"])
        if cuda:
            torch.cuda.set_rng_state(state["rng_cuda"], args.device)
        if (not 0 <= done <= UPDATES or not 0 <= samples_seen <= expected["samples_seen"]
                or scheduler.last_epoch != done or ema.n_averaged.item() != done + 1
                or len(history) != done // steps):
            raise ValueError("invalid resume counters")
        emit("resumed", arm=arm, updates=done, samples_seen=samples_seen)
        del state
        if args.stop_after is not None and args.stop_after <= done:
            emit("already_stopped", arm=arm, updates=done)
            return

    def snapshot():
        softkl.atomic_save(resume_path, dict(
            identity=expected["identity"], net=net.state_dict(), ema=ema.state_dict(),
            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), updates=done,
            samples_seen=samples_seen, history=history, rng_cpu=torch.get_rng_state(),
            rng_cuda=torch.cuda.get_rng_state(args.device) if cuda else None))

    launch = monotonic()
    cursor = visited = 0
    eval_policy = rt.with_net(ema.module)
    for epoch in range(config["epochs"]):
        started = monotonic()
        rng = np.random.default_rng(config["seed"] + epoch)
        for ids in data.batches(indices, policy.tokenizer, rng):
            cursor += 1
            visited += len(ids)
            if cursor <= done:
                if cursor == done and visited != samples_seen:
                    raise ValueError("resume sample count differs from the historical shuffle")
                continue
            auxiliary = batches.get(cursor)
            lr = optimizer.param_groups[0]["lr"]
            loss, aux_loss = update(policy, data, ids, weights, config, optimizer, scheduler, ema,
                                    rt.student, auxiliary)
            done = cursor
            samples_seen = visited
            if done == 1 or done % 100 == 0 or aux_loss is not None:
                emit("progress", arm=arm, updates=done, total=UPDATES, epoch=epoch + 1, lr=lr,
                     samples_seen=samples_seen, loss=loss.item(), alpha=None if auxiliary is None else auxiliary[2],
                     auxiliary_loss=None if aux_loss is None else aux_loss.item(),
                     seconds=monotonic() - launch)
            if done == (epoch + 1) * steps:
                break
            if (done % args.snapshot_every == 0
                    or args.stop_after is not None and done >= args.stop_after):
                snapshot()
                if args.stop_after is not None and done >= args.stop_after:
                    emit("stopped", arm=arm, updates=done, samples_seen=samples_seen)
                    return
        if len(history) == epoch:
            validation = historical._train_epoch(eval_policy, data, data.validation, None,
                                                 np.random.default_rng(config["seed"]), config["temperature"])
            record = dict(epoch=epoch + 1, validation_panel=validation, seconds=monotonic() - started)
            history.append(record)
            snapshot()
            emit("epoch_completed", arm=arm, updates=done, samples_seen=samples_seen, **record)
            if args.stop_after is not None and done >= args.stop_after and done < UPDATES:
                emit("stopped", arm=arm, updates=done, samples_seen=samples_seen)
                return
    if done != UPDATES or samples_seen != expected["samples_seen"] or len(history) != config["epochs"]:
        raise ValueError("completed sample or update budget differs from historical R4")
    state = {name: tensor.detach().cpu() for name, tensor in ema.module.state_dict().items()}
    if any(not tensor.isfinite().all() for tensor in state.values()):
        raise ValueError("nonfinite R4 EMA weights")
    return state


def train(args):
    from scripts.distill import cf_audit
    from scripts.distill.run import load_runtime

    start = monotonic()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    settings = cf_audit.setup(args.workspace)
    settings["student"] = args.workspace / formal_fit.PARENTS["R3"]
    if runtime.sha256(settings["student"]) != PARENT_SHA or runtime.sha256(settings["teacher"]) != check_causal.TEACHER:
        raise ValueError("R3 parent or teacher checkpoint hash mismatch")
    config, sources, steps = historical_inputs(args.workspace)
    train_dir = args.out / "train"
    out = train_dir / args.arm
    if not args.parity_updates:
        train_dir.mkdir(parents=True, exist_ok=True)
    with closing(load_runtime(settings, args.device, train_dir)) as rt:
        if args.device.startswith("cuda"):
            torch.use_deterministic_algorithms(False)
            torch.set_float32_matmul_precision("high")
        torch.manual_seed(config["seed"])
        emit("loading_historical_dataset", samples=SAMPLES_PER_EPOCH, seconds=monotonic() - start)
        data = historical.Dataset(sources, config)
        emit("historical_dataset_loaded", samples=len(data.tokens), indexed=data.indexed is not None,
             seconds=monotonic() - start)
        if args.parity_updates:
            if args.parity_updates > steps:
                raise ValueError("parity prefix cannot exceed one historical epoch")
            parity(rt, data, config, args.parity_updates)
            return
        with locked(train_dir / f".{args.arm}.lock"):
            batches, auxiliary_manifest = load_auxiliary(rt, args.workspace, steps, config, args.arm)
            manifest = dict(arm=args.arm, historical_arm=ARMS[args.arm], historical_identity=DAGGER_IDENTITY,
                            parent_sha256=PARENT_SHA, historical_config=config, auxiliary=auxiliary_manifest,
                            device=args.device, torch_version=str(torch.__version__),
                            indexed_collation=data.indexed is not None,
                            code_sha256={Path(path).name: runtime.sha256(path) for path in
                                         (__file__, historical.__file__, softkl.__file__, formal_fit.__file__)})
            identity = sha256(parallel.encode(manifest)).hexdigest()
            require_manifest(train_dir / f".{args.arm}.manifest.json", manifest)
            report = dict(identity=identity, arm=args.arm, parent_sha256=PARENT_SHA, version=UPDATES,
                          updates=UPDATES, samples_seen=SAMPLES_PER_EPOCH * config["epochs"],
                          auxiliary_batches=len(batches), alpha_sum=sum(batch[2] for batch in batches.values()))
            resume_path = train_dir / f".{args.arm}.resume.pt"
            if out.exists():
                emit("arm_reused", **formal_fit.require_verified(out, report))
                return
            emit("arm_started", **report, seconds=monotonic() - start)
            state = fit(args, rt, data, config, steps, batches, report, resume_path)
            if state is not None:
                if runtime.sha256(settings["student"]) != PARENT_SHA:
                    raise ValueError("R3 parent changed during training")
                receipt = formal_fit.commit_arm(out, report, state, rt.student_extra)
                resume_path.unlink(missing_ok=True)
                emit("arm_committed", **receipt, seconds=monotonic() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--snapshot-every", type=int, default=250)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--stop-after", type=int, help="save resume state and exit at this absolute update")
    action.add_argument("--parity-updates", type=int, help="check both zero-auxiliary R4 losses and exit")
    args = parser.parse_args()
    if args.device != "cpu" and not (args.device.startswith("cuda:") and args.device[5:].isdigit()):
        parser.error("expected cpu or cuda:N")
    if min(n for n in (args.snapshot_every, args.stop_after, args.parity_updates) if n is not None) < 1:
        parser.error("update counts must be positive")
    if args.stop_after is not None and args.stop_after > UPDATES:
        parser.error("--stop-after exceeds the full update count")
    args.workspace, args.out = args.workspace.resolve(), args.out.resolve()
    train(args)


if __name__ == "__main__":
    main()
