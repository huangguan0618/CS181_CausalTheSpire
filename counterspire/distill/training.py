"""Fixed-budget offline SFT on verified public-state samples."""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from .parallel import encode
from .stages import replay, select


CACHE_VERSION = 1
SAMPLE_ARRAYS = ("types", "raw", "rel", "edges", "cond", "history", "ban_cards")


@dataclass(frozen=True)
class TrainConfig:
    budget: int
    seed: int = 0
    epochs: int = 1
    batch_size: int = 8
    learning_rate: float = 1e-5
    causal_kl: float = 0.1
    min_gain: float = 0.0
    min_floor_gain: float | None = None
    min_ci: float | None = None

    def __post_init__(self):
        if (min(self.budget, self.epochs, self.batch_size) < 1
                or not math.isfinite(self.learning_rate) or self.learning_rate <= 0
                or not math.isfinite(self.causal_kl) or self.causal_kl < 0
                or not -1 <= self.min_gain <= 1
                or (self.min_floor_gain is not None and not math.isfinite(self.min_floor_gain))
                or (self.min_ci is not None and not -1 <= self.min_ci <= 1)):
            raise ValueError("invalid offline training configuration")


def objective(logits, target, anchor_logits=None, kl=0):
    """Hard teacher SFT plus optional KL(original student || current student)."""
    import torch
    import torch.nn.functional as F

    if not torch.isfinite(logits.gather(1, target[:, None])).all():
        raise ValueError("teacher target not on the student's legal support")
    ce = F.cross_entropy(logits, target)
    divergence = logits.new_zeros(())
    if kl:
        legal = torch.isfinite(logits)
        if not torch.equal(legal, torch.isfinite(anchor_logits)):
            raise ValueError("original and current student legal supports differ")
        logp = torch.log_softmax(logits, dim=-1).masked_fill(~legal, 0)
        logq = torch.log_softmax(anchor_logits, dim=-1).masked_fill(~legal, 0)
        divergence = (logq.exp().masked_fill(~legal, 0) * (logq - logp)).sum(dim=1).mean()
    return ce + kl * divergence, ce, divergence


def _fit(policy, examples, config, kl):
    import torch

    anchor = policy.net
    # SpireNet ships eval semantics for policy logits; eval does not disable gradients.
    net = deepcopy(anchor).eval()
    optimizer = torch.optim.AdamW(net.parameters(), lr=config.learning_rate)
    rng = random.Random(config.seed)
    last_loss, updates = None, 0
    for _ in range(config.epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for i in range(0, len(order), config.batch_size):
            items = [examples[j] for j in order[i:i + config.batch_size]]
            batch = policy.batch([sample for sample, _ in items])
            targets = torch.tensor([target for _, target in items], device=policy.device)
            with torch.no_grad():
                frozen = anchor(batch)["logits"] if kl else None
            loss, ce, divergence = objective(net(batch)["logits"], targets, frozen, kl)
            if not torch.isfinite(loss):
                raise ValueError("non-finite distillation loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            last_loss = {"loss": loss.item(), "sft": ce.item(), "kl": divergence.item()}
    return net, {"updates": updates, "last_batch": last_loss, "kl_weight": kl}


def _training_examples(runtime, nodes, cache_path):
    if cache_path is None:
        examples = {}
        for node in nodes:
            with replay(runtime, node) as game:
                examples[node["id"]] = (game.sample(runtime.student), node["teacher_action"])
        return examples

    import torch
    from spire.tokenize import Sample

    identity = hashlib.sha256(encode([runtime.character, runtime.ascension, runtime.provenance])).hexdigest()
    cached = {}
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        if payload["version"] == CACHE_VERSION and payload["runtime"] == identity:
            cached = payload["examples"]
    examples = {}
    added = False
    for node in nodes:
        if (node["character"] != runtime.character or node["ascension"] != runtime.ascension
                or node["provenance"] != runtime.provenance):
            raise ValueError("node provenance does not match the runtime")
        recipe = hashlib.sha256(encode([node["id"], node["seed"], node["prefix"], node["replay_hashes"]])).hexdigest()
        if recipe in cached:
            arrays, counts = cached[recipe]
            sample = Sample(counts=counts, **{name: None if value is None else value.numpy()
                                              for name, value in zip(SAMPLE_ARRAYS, arrays, strict=True)})
        else:
            with replay(runtime, node) as game:
                sample = game.sample(runtime.student)
            arrays = [getattr(sample, name) for name in SAMPLE_ARRAYS]
            cached[recipe] = ([None if array is None else torch.from_numpy(array.copy()) for array in arrays],
                              tuple(int(count) for count in sample.counts))
            added = True
        examples[node["id"]] = (sample, node["teacher_action"])
    if added:
        with TemporaryDirectory(dir=cache_path.parent) as scratch:
            temporary = Path(scratch) / cache_path.name
            torch.save({"version": CACHE_VERSION, "runtime": identity, "examples": cached}, temporary)
            temporary.replace(cache_path)
    return examples


def train_arms(runtime, nodes, scored, config, *, cache_path=None, cache_all_samples=False):
    """Recreate each unique example once; all optimization thereafter is offline."""
    selection = select(nodes, scored, config.budget, config.seed, min_gain=config.min_gain,
                       min_floor_gain=config.min_floor_gain, min_ci=config.min_ci)
    selected = {node["id"]: node for arm_nodes in selection.values() for node in arm_nodes}
    examples = _training_examples(runtime, nodes if cache_all_samples else selected.values(), cache_path)
    policies, reports = {0: runtime.student}, {0: {"updates": 0, "node_ids": []}}
    for arm, arm_nodes in selection.items():
        ids = [node["id"] for node in arm_nodes]
        net, report = _fit(runtime.student, [examples[key] for key in ids], config,
                           config.causal_kl if arm == 3 else 0)
        policies[arm], reports[arm] = runtime.with_net(net), {**report, "node_ids": ids}
    return policies, reports
