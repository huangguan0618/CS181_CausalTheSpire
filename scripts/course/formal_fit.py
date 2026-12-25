"""Fit six prespecified causal warm starts on a checked ScratchU or R3 cohort."""

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from counterspire.distill import runtime, softkl
from scripts.course import check_causal
from scripts.course.next_play import locked

ARMS = ("AllTeacher", "MatchedTeacher", "PositiveOnly", "SignedNorm", "Signed", "RandomMatched")
PARENTS = {
    "ScratchU": "runs/course-next-20261223/train/ScratchU/ScratchU.pt",
    "R3": "runs/sameobs-4m-r3-full/trained/arm-4.pt",
}
TEACHER_PATH = "runs/ironclad-main-v1/ironclad/IRONCLAD-s49r4-h18-v97070-ema.pt"
EXCLUDED = {"ScratchU": (941110,), "R3": ()}
SEED = 240612
PASSES = 4
BATCH_SIZE = 32
LR = 2e-5
ANCHOR = 1.0
GRAD_CLIP = 1.0
IGNORE = -100


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields), sort_keys=True), flush=True)


def load_cohort(source, model, block_class):
    parent, panel = check_causal.COHORTS[model]
    seeds = sorted(set(panel).difference(EXCLUDED[model]))
    games = source / model / "games"
    expected = {str(seed) for seed in seeds}
    present = {path.name for path in games.iterdir()}
    if present != expected:
        raise ValueError(f"{model} cohort mismatch: missing {sorted(expected - present)}, "
                         f"unexpected {sorted(present - expected)}")
    sources, data, counts, seen, reference = {}, [], Counter(), set(), None
    for seed in seeds:
        name = str(seed)
        directory = games / name
        try:
            receipt_path = directory / "receipt.json"
            receipt_sha = runtime.sha256(receipt_path)
            provenance, collector, ids, _, transitions = check_causal.check_game(directory, model, seed, parent)
            if reference is None:
                reference = provenance
            if (provenance != reference or provenance["commit"] != runtime.SPIRENET_COMMIT
                    or (collector != check_causal.COLLECTOR
                        and (collector != check_causal.BENCHMARK_COLLECTOR
                             or seed not in check_causal.BENCHMARK_SEEDS))):
                raise ValueError("collection provenance drift")
            if seen.intersection(ids):
                raise ValueError("duplicate intervention ID")
            seen.update(ids)
            receipt = check_causal.read_json(receipt_path)
            rows_payload = (directory / "rows.json").read_bytes()
            samples_payload = (directory / "samples.pt").read_bytes()
            sources[name] = {
                "receipt_sha256": receipt_sha, "rows_sha256": sha256(rows_payload).hexdigest(),
                "samples_sha256": sha256(samples_payload).hexdigest(), "collector_sha": collector,
            }
            if (runtime.sha256(receipt_path) != receipt_sha
                    or any(receipt[key] != sources[name][key] for key in ("rows_sha256", "samples_sha256"))):
                raise ValueError("game files changed after validation")
            rows = json.loads(rows_payload)
            block = softkl.unpack_block(torch.load(BytesIO(samples_payload), weights_only=True,
                                                   map_location="cpu"), block_class)
            data.extend(zip(rows, block, strict=True))
            counts.update(transitions)
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            raise ValueError(f"{model} seed {seed}: {exc}") from exc
    return data, sources, reference, counts


def batch_plan(count):
    """Visit every node once per pass using one shared shuffle for all arms."""
    rng = random.Random(SEED)
    plan = []
    order = list(range(count))
    rng.shuffle(order)
    # Keep the random matched cohort fixed, including its per-batch dose.
    blocks = [order[i:i + BATCH_SIZE] for i in range(0, count, BATCH_SIZE)]
    for _ in range(PASSES):
        full = [block for block in blocks if len(block)==BATCH_SIZE]
        rng.shuffle(full)
        for block in full + [b for b in blocks if len(b)<BATCH_SIZE]:
            fresh = block.copy()
            rng.shuffle(fresh)
            plan.append(fresh)
    return plan


def targets(rows, plan, arm):
    if arm not in ARMS:
        raise ValueError(f"unknown training arm {arm}")
    teacher = [row["teacher_action"] for row in rows]
    student = [row["student_action"] for row in rows]
    deltas = [row["teacher"]["delta"] for row in rows]
    # Keep random selection independent of the shared shuffle.
    rng = random.Random(SEED + 1)
    selection = {}
    batches = []
    for batch in plan:
        if arm == "AllTeacher":
            labels = [teacher[i] for i in batch]
        elif arm == "MatchedTeacher":
            labels = [teacher[i] if deltas[i] else IGNORE for i in batch]
        elif arm == "PositiveOnly":
            labels = [teacher[i] if deltas[i] > 0 else IGNORE for i in batch]
        elif arm in ("SignedNorm", "Signed"):
            labels = [teacher[i] if deltas[i] > 0 else student[i] if deltas[i] < 0 else IGNORE for i in batch]
        else:
            count = sum(deltas[i] != 0 for i in batch)
            key = tuple(sorted(batch))
            if key not in selection:
                selection[key] = set(rng.sample(key, count))
            sampled = selection[key]
            labels = [teacher[i] if i in sampled else IGNORE for i in batch]
        batches.append(labels)
    return batches


def loss(logits, parent_logits, labels, denominator):
    legal = parent_logits.isfinite()
    if (not legal.any(dim=1).all() or not torch.equal(logits.isfinite(), legal)
            or not torch.isneginf(logits[~legal]).all() or not torch.isneginf(parent_logits[~legal]).all()):
        raise ValueError("policy legal support changed")
    active = labels != IGNORE
    if not legal[active, labels[active]].all():
        raise ValueError("target action is masked by policy")
    ce = F.cross_entropy(logits, labels, ignore_index=IGNORE, reduction="sum") / denominator
    kl = softkl.kl_rows(logits, parent_logits, legal)
    # Exact equality has zero KL gradient. Avoid amplifying rounding residuals in Adam.
    kl = kl.masked_fill((logits == parent_logits).all(dim=1), 0).mean()
    return ce + ANCHOR * kl


@torch.no_grad()
def validate_policies(parent, teacher, data):
    for row, sample in data:
        batch = parent.batch([sample])
        left = parent.net(batch)["logits"][0]
        right = teacher(batch)["logits"][0]
        legal = left.isfinite()
        if (left.shape != right.shape or len(left) < sample.n_actions
                or not torch.equal(legal, right.isfinite()) or not legal.any()
                or legal[sample.n_actions:].any()
                or not torch.isneginf(left[~legal]).all() or not torch.isneginf(right[~legal]).all()
                or int(left.argmax()) != row["student_action"] or int(right.argmax()) != row["teacher_action"]):
            raise ValueError(f"recorded action or legal support mismatch for {row['id']} "
                             f"(seed {row['seed']}, step {row['step']})")


def fit(parent, samples, plan, labels, arm):
    torch.manual_seed(SEED)
    net = deepcopy(parent.net).requires_grad_(True)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0)
    for indices, labels_list in zip(plan, labels, strict=True):
        batch = parent.batch([samples[i] for i in indices])
        with torch.no_grad():
            parent_logits = parent.net(batch)["logits"]
        labels_tensor = torch.tensor(labels_list, dtype=torch.long, device=parent.device)
        active = sum(label != IGNORE for label in labels_list)
        denominator = len(labels_list) if arm in ("AllTeacher", "Signed") else max(1, active)
        optimizer.zero_grad(set_to_none=True)
        objective = loss(net(batch)["logits"], parent_logits, labels_tensor, denominator)
        if not objective.isfinite():
            raise ValueError("nonfinite training loss")
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP, error_if_nonfinite=True)
        optimizer.step()
    if any(not parameter.isfinite().all() for parameter in net.parameters()):
        raise ValueError("nonfinite fitted weights")
    return {name: tensor.detach().cpu() for name, tensor in net.state_dict().items()}


def require_verified(path, expected):
    checkpoint = path / f"{expected['arm']}.pt"
    receipt = check_causal.read_json(path / "checkpoint.json")
    if receipt != dict(expected, sha256=runtime.sha256(checkpoint)):
        raise ValueError(f"existing checkpoint receipt mismatch: {path}")
    blob = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if (blob.get("format") != 1 or blob.get("identity") != expected["identity"]
            or blob.get("report") != expected
            or not isinstance(blob.get("extra"), dict) or not blob.get("ema")
            or any(not tensor.isfinite().all() for tensor in blob["ema"].values())):
        raise ValueError(f"existing checkpoint content mismatch: {path}")
    return receipt


def commit_arm(path, report, state, extra):
    with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}-") as tmp:
        pending = Path(tmp) / path.name
        pending.mkdir()
        checkpoint = pending / f"{path.name}.pt"
        counters = {key: report[key] for key in ("version", "updates", "samples_seen")}
        softkl.atomic_save(checkpoint, dict(format=1, identity=report["identity"], ema=state,
                                           extra=extra, counters=counters, report=report))
        receipt = dict(report, sha256=runtime.sha256(checkpoint))
        (pending / "checkpoint.json").write_text(json.dumps(receipt, indent=2) + "\n")
        pending.rename(path)
    return receipt


def load_policies(parent_path, parent_sha, teacher_path, settings, provenance, device):
    from spire.evalpanel import load_policy_net
    from spire.host import real_host_spec

    localization = settings["game_dir"] / "fair-localization-eng.json"
    if runtime.sha256(localization) != runtime.BUNDLE_SHA256:
        raise ValueError("localization bundle hash mismatch")
    os.environ["SPIREHOST_LOCALIZATION"] = str(localization)
    spec = real_host_spec(settings["host_config"])
    options = dict(device=device, vocab_path=spec.vocab, catalog_path=spec.catalog)
    parent, tokenizer, _, extra = load_policy_net(parent_path, **options)
    teacher, _, _, teacher_extra = load_policy_net(teacher_path, **options)
    if (runtime.sha256(parent_path) != parent_sha or runtime.sha256(teacher_path) != check_causal.TEACHER):
        raise ValueError("checkpoint changed during load")
    from counterspire.distill.sameobs import STUDENT_WIDTHS

    runtime.check_same_observation(extra, teacher_extra, provenance["reset_flags"],
                                   provenance["teacher_reset_flags"], STUDENT_WIDTHS)
    if any(extra[key] != provenance[key] for key in ("vocab_hash", "catalog_hash")):
        raise ValueError("checkpoint and collection vocabulary or catalog mismatch")
    parent.eval().requires_grad_(False)
    teacher.eval().requires_grad_(False)
    return runtime.Policy(parent, tokenizer, None, device), teacher, extra


def train(args):
    from scripts.distill import cf_audit

    settings = cf_audit.setup(args.workspace)
    from spire.tokenize import SampleBlock

    model = args.model
    parent_sha = check_causal.COHORTS[model][0]
    parent_path, teacher_path = (args.workspace / path for path in (PARENTS[model], TEACHER_PATH))
    if runtime.sha256(parent_path) != parent_sha or runtime.sha256(teacher_path) != check_causal.TEACHER:
        raise ValueError("parent or teacher checkpoint hash mismatch")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    runtime.configure_worker(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    train_dir = args.out / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    with locked(train_dir / f".formal-{model}.lock"):
        data, sources, provenance, transitions = load_cohort(args.source, model, SampleBlock)
        rows, samples = zip(*data, strict=True)
        plan = batch_plan(len(rows))
        manifest = {
            "model": model, "parent_sha256": parent_sha, "teacher_sha256": check_causal.TEACHER,
            "training_sha256": runtime.sha256(__file__), "source_provenance": provenance,
            "source_games": sources, "excluded_seeds": list(EXCLUDED[model]),
            "nodes": [row["id"] for row in rows], "batch_plan": plan,
            "seed": SEED, "passes": PASSES, "batch_size": BATCH_SIZE, "lr": LR,
            "optimizer": "AdamW", "weight_decay": 0, "anchor": ANCHOR, "grad_clip": GRAD_CLIP,
            "device": args.device, "torch_version": str(torch.__version__),
            "transitions": {f"{int(s)}->{int(t)}": transitions[s, t]
                            for s in (False, True) for t in (False, True)},
        }
        identity = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        from scripts.course.expand_play import require_manifest

        require_manifest(train_dir / f"formal-{model}.json", manifest)
        emit("cohort_verified", model=model, games=len(sources), nodes=len(rows),
             counts=manifest["transitions"], updates=len(plan), identity=identity)
        parent = None
        for suffix in ARMS:
            arm = model + suffix
            out = train_dir / arm
            labels = targets(rows, plan, suffix)
            counts = [sum(label != IGNORE for label in batch) for batch in labels]
            report = dict(identity=identity, arm=arm, parent_sha256=parent_sha,
                          version=len(plan), updates=len(plan), samples_seen=sum(map(len, plan)),
                          ce_samples=sum(counts), ce_batches=sum(count > 0 for count in counts))
            if out.exists():
                receipt = require_verified(out, report)
                emit("arm_reused", **receipt)
                continue
            if parent is None:
                parent, teacher, extra = load_policies(parent_path, parent_sha, teacher_path, settings,
                                                       provenance, args.device)
                validate_policies(parent, teacher, data)
                del teacher
                emit("policy_roots_verified", model=model, nodes=len(rows))
            emit("arm_started", **report)
            receipt = commit_arm(out, report, fit(parent, samples, plan, labels, suffix), extra)
            emit("arm_committed", **receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=PARENTS, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
    args = parser.parse_args()
    for field in ("workspace", "source", "out"):
        setattr(args, field, getattr(args, field).resolve())
    train(args)


if __name__ == "__main__":
    main()
