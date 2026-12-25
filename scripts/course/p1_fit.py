"""Fit a 256-update R4 continuation on the verified P1 disagreement cohort."""

import argparse
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import random
from time import monotonic

import torch
from torch.nn import functional as F

from counterspire.distill import parallel, runtime, softkl
from scripts.course import check_causal, formal_fit
from scripts.course.expand_play import require_manifest
from scripts.course.next_play import locked


ARMS = ("R4AllTeacher", "R4RandomMatched", "R4PositiveOnly", "R4Signed")
PARENT_PATH = Path("runs/sameobs-4m-r4-full/trained/arm-4.pt")
PARENT_SHA = "e530446c957fbeeda04dd81d859f2ecd1996ef947058505a591e2f30cb5d27fa"
BATCH_SIZE = 32
UPDATES = 256
LR = 2e-5
ANCHOR = 1.0
GRAD_CLIP = 1.0
SEED = 240612
PLAN_FIELDS = dict(parent_sha256=PARENT_SHA, updates=UPDATES, samples_seen=BATCH_SIZE * UPDATES)
emit = formal_fit.emit


def load_cohort(source, workspace, block_class):
    from scripts.course.p1_collect_audit import audit

    complete_path = source / "complete.json"
    complete_payload = complete_path.read_bytes()
    complete = json.loads(complete_payload, object_pairs_hook=check_causal.unique_object)
    complete_sha = sha256(complete_payload).hexdigest()
    audited = audit(source, allow_incomplete=False, workspace=workspace)
    if audited != complete or audited["complete"] is not True:
        raise ValueError("completed collection differs from the current audit")
    rows, samples, receipts = [], [], {}
    provenance = None
    receipt_set = sha256()
    for seed in complete["seeds"]:
        directory = source / "games" / str(seed)
        receipt_payload = (directory / "receipt.json").read_bytes()
        rows_payload = (directory / "rows.json").read_bytes()
        samples_payload = (directory / "samples.pt").read_bytes()
        receipt = json.loads(receipt_payload, object_pairs_hook=check_causal.unique_object)
        if (receipt["seed"] != seed or receipt["policy"] != "ema"
                or receipt["parent_sha256"] != PARENT_SHA or receipt["teacher_sha256"] != check_causal.TEACHER
                or receipt["rows_sha256"] != sha256(rows_payload).hexdigest()
                or receipt["samples_sha256"] != sha256(samples_payload).hexdigest()):
            raise ValueError(f"collection identity mismatch at seed {seed}")
        current = check_causal.common_provenance(receipt["provenance"], PARENT_SHA)
        if provenance is None:
            provenance = current
        if current != provenance or current["commit"] != runtime.SPIRENET_COMMIT:
            raise ValueError(f"collection runtime provenance drift at seed {seed}")
        game_rows = json.loads(rows_payload, object_pairs_hook=check_causal.unique_object)
        block = softkl.unpack_block(
            torch.load(BytesIO(samples_payload), weights_only=True, map_location="cpu"), block_class,
        )
        for row, sample in zip(game_rows, block, strict=True):
            rows.append(row)
            samples.append(sample)
        receipt_sha = sha256(receipt_payload).hexdigest()
        receipts[str(seed)] = receipt_sha
        receipt_set.update(f"{seed} {receipt_sha}\n".encode())

    if (receipt_set.hexdigest() != complete["receipt_set_sha256"] or len(rows) != complete["pairs"]
            or len({row["id"] for row in rows}) != len(rows) or runtime.sha256(complete_path) != complete_sha):
        raise ValueError("collection changed or repeated intervention IDs")
    return rows, samples, provenance, dict(complete_sha256=complete_sha, receipts=receipts, audit=audited)


def batches(pool, seed):
    """Shuffle each pass and use full batches even across pass boundaries."""
    rng = random.Random(seed)
    order = []
    while len(order) < BATCH_SIZE * UPDATES:
        visit = list(pool)
        rng.shuffle(visit)
        order.extend(visit)
    return [order[start:start + BATCH_SIZE] for start in range(0, BATCH_SIZE * UPDATES, BATCH_SIZE)]


def make_plan(rows):
    all_rows = list(range(len(rows)))
    deltas = [row["teacher"]["delta"] for row in rows]
    signed = [i for i, delta in enumerate(deltas) if delta != 0]
    positive = [i for i in signed if deltas[i] > 0]
    random_matched = sorted(random.Random(SEED + 1).sample(all_rows, len(signed)))
    pools = dict(zip(ARMS, (all_rows, random_matched, positive, signed), strict=True))
    # With a full batch available, no within-pass duplicates can occur. A pass
    # boundary may revisit a node after independently reshuffling the next pass.
    for arm, pool in pools.items():
        if len(pool) < BATCH_SIZE:
            raise ValueError(f"{arm} has only {len(pool)} eligible nodes for batch size {BATCH_SIZE}")
    if len(positive) == len(signed):
        raise ValueError("P1 cohort contains no negative intervention labels")
    supervised = {arm: batches(pool, SEED) for arm, pool in pools.items()}
    anchors = batches(all_rows, SEED + 2)
    return pools, supervised, anchors


def legal_support(logits, expected=None):
    legal = logits.isfinite()
    if (not bool(legal.any(dim=1).all()) or not bool(torch.isneginf(logits[~legal]).all())
            or (expected is not None and not torch.equal(legal, expected))):
        raise ValueError("policy legal support differs from the reference")
    return legal


def actions(rows, key, device):
    return torch.tensor([row[key] for row in rows], dtype=torch.long, device=device)


@torch.no_grad()
def measure(net, policy, rows, samples, teacher=None, parent_support=None):
    probabilities, masks = [], []
    for start in range(0, len(rows), BATCH_SIZE):
        group = rows[start:start + BATCH_SIZE]
        observations = samples[start:start + BATCH_SIZE]
        batch = policy.batch(observations)
        logits = net(batch)["logits"]
        legal = legal_support(logits)
        if parent_support is not None and not torch.equal(legal.cpu(), parent_support[start // BATCH_SIZE]):
            raise ValueError(f"fitted policy changed legal support in batch starting at {group[0]['id']}")
        s = actions(group, "student_action", policy.device)
        t = actions(group, "teacher_action", policy.device)
        pair = torch.stack((s, t), dim=1)
        widths = torch.tensor([observation.n_actions for observation in observations], device=policy.device)
        padded = torch.arange(legal.shape[1], device=policy.device) >= widths[:, None]
        if (not bool(legal.gather(1, pair).all()) or bool((legal & padded).any())
                or bool((widths > legal.shape[1]).any())):
            raise ValueError(f"packed sample has an invalid label or action width in batch starting at {group[0]['id']}")
        if teacher is not None:
            teacher_logits = teacher(batch)["logits"]
            legal_support(teacher_logits, legal)
            mismatch = (logits.argmax(dim=1) != s) | (teacher_logits.argmax(dim=1) != t)
            # The collection checks single-observation replay. Recheck disputed
            # decisions on that same shape before accepting a batched near tie.
            for index in mismatch.nonzero(as_tuple=True)[0].tolist():
                formal_fit.validate_policies(policy, teacher, [(group[index], observations[index])])
        probabilities.append(logits.softmax(dim=1).gather(1, pair).cpu())
        masks.append(legal.cpu())
    return torch.cat(probabilities), masks


def probability_report(rows, pool, before, after, signed):
    result = {}
    deltas = [row["teacher"]["delta"] for row in rows]
    groups = {"all_nodes": range(len(rows)), "supervised_pool": pool}
    for name, indices in groups.items():
        for sign in (-1, 0, 1):
            chosen = [i for i in indices if deltas[i] == sign]
            if not chosen:
                continue
            initial, final = before[chosen], after[chosen]
            change = final - initial
            entry = {"nodes": len(chosen), "changed": int((initial != final).any(dim=1).sum())}
            for column, action in enumerate(("r4", "teacher")):
                entry[action] = dict(before=initial[:, column].mean().item(),
                                     after=final[:, column].mean().item(),
                                     change=change[:, column].mean().item())
            if name == "supervised_pool":
                entry["target"] = "r4" if signed and sign < 0 else "teacher"
            result[f"{name}/{sign:+}"] = entry
    return result


def fit(parent, rows, samples, supervised, anchors, arm):
    net = deepcopy(parent.net).requires_grad_(True)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0)
    signed = arm == "R4Signed"
    gradient_stats = {}
    total_grad_norm = ce_grad_norm = 0.0
    for update, (indices, anchor_ids) in enumerate(zip(supervised, anchors, strict=True), start=1):
        group = [rows[i] for i in indices]
        deltas = torch.tensor([row["teacher"]["delta"] for row in group], device=parent.device)
        labels = actions(group, "teacher_action", parent.device)
        if signed:
            if bool((deltas == 0).any()):
                raise ValueError("Signed sampled a zero-delta node")
            labels = torch.where(deltas < 0, actions(group, "student_action", parent.device), labels)

        optimizer.zero_grad(set_to_none=True)
        batch = parent.batch([samples[i] for i in indices])
        anchor_batch = parent.batch([samples[i] for i in anchor_ids])
        anchor_logits = net(anchor_batch)["logits"]
        with torch.no_grad():
            reference = parent.net(anchor_batch)["logits"]
        legal = legal_support(reference)
        legal_support(anchor_logits, legal)
        kl = softkl.kl_rows(anchor_logits, reference, legal)
        kl = kl.masked_fill((anchor_logits == reference).all(dim=1), 0).mean()
        logits = net(batch)["logits"]
        if not bool(legal_support(logits).gather(1, labels[:, None]).all()):
            raise ValueError("supervised action is masked")
        ce = F.cross_entropy(logits, labels)
        loss = ce + ANCHOR * kl
        if not bool(loss.isfinite()):
            raise ValueError(f"nonfinite training loss at update {update}")

        ce_gradient, = torch.autograd.grad(ce, logits, retain_graph=True)
        selected_gradient = ce_gradient.gather(1, labels[:, None]).flatten()
        if not bool(ce_gradient.isfinite().all()) or bool((selected_gradient > 0).any()):
            raise ValueError(f"invalid supervised target gradient at update {update}")
        gradients, labels_deltas = selected_gradient.detach().cpu(), deltas.cpu()
        for sign in (-1, 0, 1):
            values = gradients[labels_deltas == sign]
            if len(values):
                entry = gradient_stats.setdefault(f"{sign:+}", dict(seen=0, nonzero=0, abs_sum=0.0))
                entry["seen"] += len(values)
                entry["nonzero"] += int((values < 0).sum())
                entry["abs_sum"] += values.abs().sum().item()
        ce_norm = ce_gradient.norm().item()
        ce_grad_norm += ce_norm
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP, error_if_nonfinite=True).item()
        total_grad_norm += grad_norm
        optimizer.step()
        if update == 1 or update % 32 == 0:
            emit("progress", arm=arm, update=update, ce=ce.item(), kl=kl.item(),
                 ce_logit_gradient_norm=ce_norm, parameter_gradient_norm=grad_norm)

    if not gradient_stats or not total_grad_norm or any(not stat["nonzero"] for stat in gradient_stats.values()):
        raise ValueError("supervision did not produce gradients for every sampled transition class")
    for stats in gradient_stats.values():
        stats["mean_abs_target_logit_gradient"] = stats.pop("abs_sum") / stats["seen"]
    stats = dict(target_logit_gradients=gradient_stats, mean_ce_logit_gradient_norm=ce_grad_norm / UPDATES,
                 mean_parameter_gradient_norm=total_grad_norm / UPDATES)
    if any(not bool(weight.isfinite().all()) for weight in net.state_dict().values()):
        raise ValueError("trained policy weights are nonfinite")
    return net, stats


def train(args):
    from scripts.distill import cf_audit

    start = monotonic()
    settings = cf_audit.setup(args.workspace)
    from spire.tokenize import SampleBlock

    train_dir = args.out / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    output = train_dir / args.arm
    parent_path = args.workspace / PARENT_PATH
    teacher_path = args.workspace / formal_fit.TEACHER_PATH
    if runtime.sha256(parent_path) != PARENT_SHA or runtime.sha256(teacher_path) != check_causal.TEACHER:
        raise ValueError("R4 EMA container or teacher checkpoint has the wrong SHA-256")

    with locked(train_dir / f".{args.arm}.lock"):
        rows, samples, provenance, source = load_cohort(args.out / "collect", args.workspace, SampleBlock)
        pools, supervised, anchors = make_plan(rows)
        manifest = dict(source=source, provenance=provenance, parent_weights="ema",
                        parent_sha256=PARENT_SHA, teacher_sha256=check_causal.TEACHER,
                        training_sha256=runtime.sha256(__file__), batch_size=BATCH_SIZE,
                        anchor_batch_size=BATCH_SIZE, updates=UPDATES, lr=LR, anchor=ANCHOR,
                        optimizer="AdamW", weight_decay=0, grad_clip=GRAD_CLIP, seed=SEED,
                        nodes=[row["id"] for row in rows], pools=pools,
                        supervision_batches=supervised, anchor_batches=anchors, output_weights="final")
        identity = sha256(parallel.encode(manifest)).hexdigest()
        with locked(train_dir / ".p1-manifest.lock"):
            require_manifest(train_dir / "p1-manifest.json", manifest)
        emit("cohort_verified", arm=args.arm, games=len(source["receipts"]), nodes=len(rows),
             pool_sizes={arm: len(pool) for arm, pool in pools.items()}, identity=identity,
             seconds=monotonic() - start)
        report = dict(PLAN_FIELDS, arm=args.arm, version=UPDATES, identity=identity,
                      anchor_samples_seen=PLAN_FIELDS["samples_seen"], supervised_pool_nodes=len(pools[args.arm]),
                      torch_version=str(torch.__version__), device=args.device, output_weights="final",
                      parent_weights="ema")
        if output.exists():
            saved = check_causal.read_json(output / "checkpoint.json")
            if any(saved.get(key) != value for key, value in report.items()):
                raise ValueError(f"existing checkpoint configuration differs for {args.arm}")
            saved.pop("sha256")
            emit("arm_reused", **formal_fit.require_verified(output, saved))
            return
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        runtime.configure_worker(args.device)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(SEED)
        parent, teacher, extra = formal_fit.load_policies(
            parent_path, PARENT_SHA, teacher_path, settings, provenance, args.device,
        )
        before, support = measure(parent.net, parent, rows, samples, teacher=teacher)
        del teacher
        emit("policy_roots_verified", arm=args.arm, nodes=len(rows), seconds=monotonic() - start)
        net, gradients = fit(parent, rows, samples, supervised[args.arm], anchors, args.arm)
        after, _ = measure(net, parent, rows, samples, parent_support=support)
        if torch.equal(before, after):
            raise ValueError("fitted policy did not change any target probabilities")
        report.update(gradients, probabilities=probability_report(
            rows, pools[args.arm], before, after, args.arm == "R4Signed",
        ))
        state = {key: value.detach().cpu() for key, value in net.state_dict().items()}
        if runtime.sha256(parent_path) != PARENT_SHA:
            raise ValueError("parent checkpoint changed during fitting")
        receipt = formal_fit.commit_arm(output, report, state, extra)
        emit("arm_committed", arm=args.arm, identity=identity, sha256=receipt["sha256"],
             probabilities=report["probabilities"], seconds=monotonic() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    args = parser.parse_args()
    args.workspace, args.out = args.workspace.resolve(), args.out.resolve()
    train(args)


if __name__ == "__main__":
    main()
