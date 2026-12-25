"""Measure the R4WSigned objective and inherited action probabilities without updating weights."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
from time import monotonic, sleep

import numpy as np
import torch
from torch.nn import functional as F

from counterspire.distill import parallel, runtime, softkl
from counterspire.distill import softkl_training as historical
from scripts.course import formal_fit, r4_fit
from scripts.distill import cf_audit


CHECKPOINTS = {
    "R3": (formal_fit.PARENTS["R3"], r4_fit.PARENT_SHA),
    "R4": ("runs/sameobs-4m-r4-full/trained/arm-4.pt",
           "e530446c957fbeeda04dd81d859f2ecd1996ef947058505a591e2f30cb5d27fa"),
    "R4WSigned": ("runs/course-r4signed-1224/train/R4WSigned/R4WSigned.pt",
                  "a7669578f67d208ec4fe39c3c37d6e9c693d706dbed4349feb239384ea8fa29c"),
}
HISTORICAL = Path("runs/course-r4signed-1224")
WITHIN_EPOCH = (9, 29, 49)
MODULES = (formal_fit, historical, r4_fit, softkl)


def write_json(out, name, content):
    parallel.write_manifest(out / name, content)


def source_metadata(sources):
    columns = ("kl_t_s", "values", "macro", "is_disagree")
    entries = {name: [] for name in columns}
    counts = []
    for directory, row in sources:
        data = read_shard(directory, row)
        counts.append(data["block"]["counts"][:, 0].numpy().copy())
        for name in columns:
            entries[name].append(data["meta"][name].numpy())
    return np.concatenate(counts), [np.concatenate(entries[name]) for name in columns]


def read_shard(directory, row):
    data = softkl.load_shard(directory / row["shard"])
    if data["run"]["seed"] != row["seed"] or data["run"]["decisions"] != row["decisions"]:
        raise ValueError(f"historical source seed or row count differs: {directory / row['shard']}")
    return data


def main_probes(sources, config, schedule):
    from spire.tokenize import SampleBlock

    tokens, arrays = source_metadata(sources)
    options, weights, _ = historical.select_indices(*arrays, config["seed"])
    # Dataset.batches depends only on tokens and batch_size. Full blocks are loaded below on demand.
    dataset = object.__new__(historical.Dataset)
    dataset.tokens, dataset.batch_size = tokens, config["batch_size"]
    probes = []
    for epoch in range(config["epochs"]):
        selected = {schedule[epoch * 60 + index][0] - epoch * 6724: epoch * 60 + index
                    for index in WITHIN_EPOCH}
        rng = np.random.default_rng(config["seed"] + epoch)
        for step, ids in enumerate(dataset.batches(options[4], None, rng), 1):
            if step in selected:
                probes.append((selected[step], ids.copy()))
            if step == max(selected):
                break

    wanted = {}
    offsets = np.cumsum([0, *(row["decisions"] for _, row in sources)])
    assembled = {}
    for aux_index, ids in probes:
        assembled[aux_index] = [None] * len(ids)
        for pos, item in enumerate(ids):
            shard = int(np.searchsorted(offsets[1:], item, side="right"))
            wanted.setdefault(shard, []).append((aux_index, pos, int(item - offsets[shard])))
    for shard in sorted(wanted):
        directory, row = sources[shard]
        data = read_shard(directory, row)
        if not torch.equal(data["teacher"].isfinite(), data["legal"]):
            raise ValueError(f"teacher support differs: {row['shard']}")
        block = softkl.unpack_block(data["block"], SampleBlock)
        for aux_index, pos, local in wanted[shard]:
            sample = block[local]
            size = sample.n_actions
            assembled[aux_index][pos] = (
                sample, data["teacher"][local, :size].clone(), data["legal"][local, :size].clone(),
            )

    for aux_index, ids in probes:
        yield aux_index, ids, weights[ids], assembled[aux_index]


def load_auxiliary(workspace, manifest):
    from spire.tokenize import SampleBlock

    data, sources, provenance, _ = formal_fit.load_cohort(workspace / r4_fit.SOURCE, "R3", SampleBlock)
    rows, samples = zip(*data, strict=True)
    frozen = workspace / HISTORICAL / "refs/formal-R3.json"
    if runtime.sha256(frozen) != "cc07d9b2504f965a99dfd3c141aab47a0e5fe07ebf8d0439198d17c97225a911":
        raise ValueError("unexpected frozen cohort digest")
    ref = json.loads(frozen.read_bytes())
    plans = formal_fit.batch_plan(len(rows))
    if (sources != ref["source_games"] or provenance != ref["source_provenance"]
            or [row["id"] for row in rows] != ref["nodes"] or plans != ref["batch_plan"]):
        raise ValueError("auxiliary cohort differs from frozen inputs")
    actual = dict(source_games=sources, source_provenance=provenance, nodes=ref["nodes"], plan=plans,
                  labels=formal_fit.targets(rows, plans, "Signed"),
                  schedule=[[step, alpha] for step, (_, alpha) in r4_fit.auxiliary_slots(
                      "R4WSigned", 6724, 4).items()],
                  anchor=1.0, ce_denominator=32)
    if actual != manifest["auxiliary"]:
        raise ValueError("reconstructed auxiliary objective differs from training manifest")
    signs = [row["teacher"]["delta"] for row in rows]
    if (signs.count(1), signs.count(-1), signs.count(0)) != (68, 49, 1803):
        raise ValueError("auxiliary sign counts changed")
    return rows, samples, actual, signs


def load_policies(workspace, settings, device):
    from spire.evalpanel import load_policy_net
    from spire.host import real_host_spec

    localization = settings["game_dir"] / "fair-localization-eng.json"
    if runtime.sha256(localization) != runtime.BUNDLE_SHA256:
        raise ValueError("localization bundle differs from the collection")
    os.environ["SPIREHOST_LOCALIZATION"] = str(localization)
    spec = real_host_spec(settings["host_config"])
    policies = {}
    for key, (relative, digest) in CHECKPOINTS.items():
        path = workspace / relative
        if runtime.sha256(path) != digest:
            raise ValueError(f"checkpoint digest differs: {path}")
        net, tokenizer, _, _ = load_policy_net(
            path, device=device, vocab_path=spec.vocab, catalog_path=spec.catalog,
        )
        policies[key] = runtime.Policy(net.eval().requires_grad_(True), tokenizer, None, device)
    return policies


@torch.no_grad()
def probabilities(policies, rows, samples, signs):
    active = [i for i, sign in enumerate(signs) if sign]
    measured = []
    for start in range(0, len(active), 32):
        ids = active[start:start + 32]
        examples = [samples[i] for i in ids]
        predictions, baseline = {}, None
        for name, policy in policies.items():
            logits = policy.net(policy.batch(examples))["logits"]
            legal = logits.isfinite()
            if baseline is None:
                baseline = legal
                if logits.argmax(dim=-1).tolist() != [rows[i]["student_action"] for i in ids]:
                    raise ValueError("recorded R3 greedy actions differ from restored R3")
            if not torch.equal(legal, baseline):
                raise ValueError(f"{name} legal support differs from R3")
            predictions[name] = (logits.float().softmax(dim=-1).tolist(), logits.argmax(dim=-1).tolist())
        for pos, i in enumerate(ids):
            row = rows[i]
            teacher, student = row["teacher_action"], row["student_action"]
            target = teacher if signs[i] > 0 else student
            if teacher == student or not bool(baseline[pos, teacher] and baseline[pos, student]):
                raise ValueError(f"expected two distinct legal recorded actions: {row['id']}")
            measured.append(dict(
                id=row["id"], seed=row["seed"], step=row["step"], sign=signs[i],
                teacher_action=teacher, student_action=student, target_action=target,
                models={name: dict(teacher=p[pos][teacher], student=p[pos][student], target=p[pos][target],
                                   greedy_action=greedy[pos], target_is_greedy=greedy[pos] == target)
                        for name, (p, greedy) in predictions.items()},
            ))
    return measured


def grad_vector(loss, parameters, retain_graph=True):
    grads = torch.autograd.grad(loss, parameters, retain_graph=retain_graph, allow_unused=True)
    vector = torch.cat([torch.zeros_like(p).flatten() if g is None else g.detach().float().flatten()
                        for p, g in zip(parameters, grads, strict=True)])
    if not vector.isfinite().all():
        raise ValueError("nonfinite gradient")
    return vector


def main_loss(policy, main, weights, temperature):
    samples, targets, masks = zip(*main, strict=True)
    batch = policy.batch(samples)
    shape = batch["act_mask"].shape
    target = torch.full(shape, -torch.inf)
    legal = torch.zeros(shape, dtype=torch.bool)
    for index, (target_row, mask) in enumerate(zip(targets, masks, strict=True)):
        target[index, :len(target_row)] = target_row
        legal[index, :len(mask)] = mask
    legal = legal.to(policy.device)
    precision = torch.autocast("cuda", dtype=torch.bfloat16) if policy.device.startswith("cuda") else nullcontext()
    with precision:
        logits = policy.net(batch)["logits"]
    if not torch.equal(logits.isfinite(), legal):
        raise ValueError("main training support differs from historical masks")
    rows = softkl.kl_rows(logits, target.to(policy.device), legal, temperature)
    return softkl.soft_loss(rows, torch.from_numpy(weights).to(policy.device))


def directions(policy, parent, main, weights, aux, labels, signs, temperature, check):
    parameters = tuple(policy.net.parameters())
    main_objective = main_loss(policy, main, weights, temperature)
    vectors = {"main": grad_vector(main_objective, parameters, retain_graph=False)}
    with r4_fit.formal_precision():
        batch = parent.batch(aux)
        with torch.no_grad():
            target = parent.net(batch)["logits"]
        logits = policy.net(batch)["logits"]
        labels = torch.tensor(labels, dtype=torch.long, device=policy.device)
        signs = torch.tensor(signs, device=policy.device)
        positive = labels.masked_fill(signs != 1, formal_fit.IGNORE)
        negative = labels.masked_fill(signs != -1, formal_fit.IGNORE)
        losses = {
            "positive": F.cross_entropy(logits, positive, ignore_index=formal_fit.IGNORE, reduction="sum") / 32,
            "negative": F.cross_entropy(logits, negative, ignore_index=formal_fit.IGNORE, reduction="sum") / 32,
        }
        kl = softkl.kl_rows(logits, target, target.isfinite())
        kl = kl.masked_fill((logits == target).all(dim=1), 0)
        losses["anchor_active"] = kl.masked_fill(signs == 0, 0).mean()
        losses["anchor_neutral"] = kl.masked_fill(signs != 0, 0).mean()
        reference = formal_fit.loss(logits, target, labels, 32)
        torch.testing.assert_close(sum(losses.values()), reference, atol=1e-6, rtol=1e-5)
        for key, loss in losses.items():
            vectors[key] = grad_vector(loss, parameters)
        vectors["anchor"] = vectors["anchor_active"] + vectors["anchor_neutral"]
        vectors["signed_ce"] = vectors["positive"] + vectors["negative"]
        vectors["auxiliary"] = vectors["signed_ce"] + vectors["anchor"]
        vectors["joint"] = vectors["main"] + vectors["auxiliary"]
        if check:
            torch.testing.assert_close(vectors["auxiliary"], grad_vector(reference, parameters, retain_graph=False),
                                       atol=3e-6, rtol=2e-4)
    norms = {key: v.norm().item() for key, v in vectors.items()}
    dots, cosines = {}, {}
    for a, b in combinations(vectors, 2):
        key = f"{a}__{b}"
        dots[key] = torch.dot(vectors[a], vectors[b]).item()
        norm_product = norms[a] * norms[b]
        cosines[key] = dots[key] / norm_product if norm_product else None
    return dict(
        losses={"main": main_objective.item(), "anchor": kl.mean().item(),
                **{key: value.item() for key, value in losses.items()}},
        norms=norms, dots=dots, cosines=cosines, joint_clip_scale=min(1.0, 1.0 / (norms["joint"] + 1e-6)),
        aux_gradient_parity_checked=check,
    )


def verify_and_wait_for_gpu():
    for _ in range(30):
        compute = subprocess.check_output(
            ["nvidia-smi", "-i", "3", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        ).strip()
        mem, utilization = map(int, subprocess.check_output(
            ["nvidia-smi", "-i", "3", "--query-gpu=memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True,
        ).strip().split(","))
        if not compute and mem < 256 and utilization == 0:
            return
        sleep(2)
    raise RuntimeError("physical GPU 3 is occupied")


def run(workspace, out, device):
    started = monotonic()
    settings = cf_audit.setup(workspace)
    history_path = workspace / HISTORICAL / "train/.R4WSigned.manifest.json"
    manifest = json.loads(history_path.read_bytes())
    identity = sha256(parallel.encode(manifest)).hexdigest()
    receipt = json.loads((workspace / HISTORICAL / "train/R4WSigned/checkpoint.json").read_bytes())
    if identity != receipt["identity"] or manifest["arm"] != "R4WSigned":
        raise ValueError("training manifest differs from the checkpoint receipt")
    for module in MODULES:
        path = Path(module.__file__)
        if runtime.sha256(path) != manifest["code_sha256"][path.name]:
            raise ValueError(f"original objective source differs: {path}")
    config, sources, steps = r4_fit.historical_inputs(workspace)
    if config != manifest["historical_config"] or steps != 6724:
        raise ValueError("main training configuration differs from the checkpoint receipt")
    rows, samples, auxiliary, signs = load_auxiliary(workspace, manifest)
    formal_fit.emit("cohort_verified", nodes=len(rows), seconds=monotonic() - started)
    probes = list(main_probes(sources, config, auxiliary["schedule"]))
    formal_fit.emit("cpu_preparation_complete", probes=len(probes), seconds=monotonic() - started)
    if device.startswith("cuda"):
        verify_and_wait_for_gpu()
    torch.set_float32_matmul_precision("high")
    policies = load_policies(workspace, settings, device)
    with r4_fit.formal_precision():
        measured = probabilities(policies, rows, samples, signs)
    write_json(out, "probabilities.json", measured)
    gradients = []
    for offset, (aux_index, ids, weights, main) in enumerate(probes):
        batch = auxiliary["plan"][aux_index]
        batch_signs = [signs[i] for i in batch]
        update, alpha = auxiliary["schedule"][aux_index]
        if alpha != 1.0:
            raise ValueError("expected constant auxiliary multiplier")
        values = {
            name: directions(policy, policies["R3"], main, weights, [samples[i] for i in batch],
                             auxiliary["labels"][aux_index], batch_signs, config["temperature"], offset == 0)
            for name, policy in policies.items()
        }
        gradients.append(dict(
            step=update, aux_index=aux_index, epoch=aux_index // 60 + 1, main_ids=ids.tolist(),
            main_weight_sum=float(weights.sum()), main_weight_min=float(weights.min()),
            main_weight_max=float(weights.max()), positive=batch_signs.count(1),
            negative=batch_signs.count(-1), neutral=batch_signs.count(0),
            aux_ids=[rows[i]["id"] for i in batch], alpha=alpha, models=values,
        ))
        write_json(out, "gradients.json", gradients)
        formal_fit.emit("probe_complete", update=update, seconds=monotonic() - started)
    write_json(out, "metadata.json", dict(
        status="complete", code_sha256=runtime.sha256(Path(__file__)),
        historical_manifest_identity=identity, historical_identity=r4_fit.DAGGER_IDENTITY,
        historical_code_sha256=manifest["code_sha256"], checkpoints=CHECKPOINTS,
        device=torch.cuda.get_device_name(device) if device.startswith("cuda") else "cpu",
        torch_version=str(torch.__version__), seconds=monotonic() - started,
        total_updates=r4_fit.UPDATES, main_rows=r4_fit.SAMPLES_PER_EPOCH, config=config,
        aux_batch_counts=[dict(positive=sum(signs[i] == 1 for i in ids),
                               negative=sum(signs[i] == -1 for i in ids))
                          for ids in auxiliary["plan"]],
        within_epoch_aux_indices_zero_based=WITHIN_EPOCH,
        probability_nodes=len(measured), gradient_probes=len(gradients),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run(args.workspace.resolve(), args.out.resolve(), args.device)
