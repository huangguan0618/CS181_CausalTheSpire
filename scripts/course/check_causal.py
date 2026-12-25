"""Independently audit the two cluster causal cohorts on CPU."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import pickle
import re
import sys


TEACHER = "c8a7ca1c4192d51245db76fada53df00b3df8d19988e36d21cc34904939ceae0"
COHORTS = {
    "ScratchU": ("cb31ef1839901bc71987817deb64de120cd0734cee2d01eca8f9156bda507c7b", range(941001, 941241)),
    "R3": ("c53fc01f934d81abe2e77b5b3621eb69b14ffd63deeea954e20296c83c8d4f87", range(951001, 951241)),
}
GAME_HASH = "395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0"
COLLECTOR = "72fbb5cad32d8cf9ebfef87f8a3772a9a27e38ee7d108b66716030a36ad6ace1"
BENCHMARK_COLLECTOR = "89ea4617b945363fc0157992efbffd3cb21e2a44e5722c056fdcbb58b2b41a52"
BENCHMARK_SEEDS = {941001, 941002, 951001}
NODES_PER_GAME = 8
DECISION_LIMIT = 10_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def is_hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def is_int(value, low=0, high=None):
    return type(value) is int and low <= value and (high is None or value <= high)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key {key}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_object)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def common_provenance(provenance, parent):
    require(provenance["student_sha256"] == parent and provenance["teacher_sha256"] == TEACHER,
            "checkpoint provenance mismatch")
    require(provenance["game"] == "v0.115.0" and provenance["game_sha256"] == GAME_HASH,
            "wrong game version or binary hash")
    require(is_hash(provenance["removal_ratings_sha256"]), "invalid removal ratings hash")
    require(all(type(provenance[key]) is int for key in
                ("vocab_hash", "catalog_hash", "reset_flags", "teacher_reset_flags")),
            "invalid vocabulary, catalog, or reset settings")
    require(provenance["reset_flags"] == provenance["teacher_reset_flags"], "different policy reset flags")
    command = provenance["host_command"]
    require(isinstance(command, list) and len(command) >= 3 and all(isinstance(arg, str) for arg in command),
            "invalid host command")
    # Workspace mount paths can vary across workers. Compare executable names and arguments.
    return {key: value for key, value in provenance.items() if key not in {"student_sha256", "host_command"}} | {
        "host_command": [Path(command[0]).name, Path(command[1]).name, *command[2:]],
    }


def terminal(row, seed):
    require(row["seed"] == str(seed), "terminal seed mismatch")
    require(type(row["win"]) is bool and row["cap_timeout"] is False and row.get("cap") is None,
            "terminal outcome is capped or missing")
    require(is_int(row["decisions"], 1, DECISION_LIMIT) and is_int(row["floor"]),
            "invalid terminal decision count or floor")


def check_samples(path, rows):
    import torch

    block = torch.load(path, weights_only=True, map_location="cpu")
    counts = block["counts"]
    require(counts.dtype in (torch.int16, torch.int32, torch.int64) and counts.numel() == 4 * len(rows),
            "packed sample count mismatch")
    counts = counts.reshape(len(rows), 4)
    require((counts >= 0).all().item(), "negative packed sample counts")
    total_rows = counts.sum().item()
    for key in ("raw", "rel", "types"):
        require(block[key].shape[0] == total_rows, f"packed {key} row count mismatch")
    for key in ("cond", "history", "ban_cards"):
        tensor = block[key]
        require((key == "ban_cards" and tensor is None) or tensor.shape[0] == len(rows),
                f"packed {key} sample count mismatch")
    edge_counts = block["edge_counts"]
    require(edge_counts.shape == (len(rows),) and (edge_counts >= 0).all().item()
            and edge_counts.sum().item() == block["edges"].shape[0], "packed edge count mismatch")
    for row, width in zip(rows, counts[:, 3].tolist(), strict=True):
        require(max(row["student_action"], row["teacher_action"]) < width,
                f"action index exceeds packed sample width at step {row['step']}")


def check_game(directory, model, seed, parent):
    receipt = read_json(directory / "receipt.json")
    require(type(receipt["seed"]) is int and receipt["seed"] == seed, "receipt seed mismatch")
    require(receipt["parent_sha256"] == parent and receipt["teacher_sha256"] == TEACHER,
            "wrong receipt checkpoints")
    require(receipt["arm"] == model, "wrong receipt arm")
    expected_worker = 2 if model == "R3" else (seed - 941001) % 2
    require(type(receipt["gpu"]) is int and receipt["gpu"] == expected_worker, "wrong worker for seed")
    require(is_hash(receipt["collector_sha"]), "invalid collector SHA-256")
    if receipt["collector_sha"] != BENCHMARK_COLLECTOR:
        expected_rank = (seed - 951001) % 4 if model == "R3" else ((seed - 941001) // 2) % 2
        require(type(receipt["rank"]) is int and receipt["rank"] == expected_rank, "wrong worker rank for seed")
    provenance = common_provenance(receipt["provenance"], parent)
    require(receipt["control_verified"] is True, "no verified student replay control")
    natural_sec, total_sec = receipt["natural_sec"], receipt["total_sec"]
    require(all(type(value) in (int, float) and math.isfinite(value) for value in (natural_sec, total_sec))
            and 0 <= natural_sec <= total_sec, "invalid collection times")

    rows_path, samples_path = directory / "rows.json", directory / "samples.pt"
    for field, path in (("rows_sha256", rows_path), ("samples_sha256", samples_path)):
        require(sha256(path) == receipt[field], f"{path.name} SHA-256 mismatch")
    rows = read_json(rows_path)
    require(type(rows) is list and len(rows) == NODES_PER_GAME, "wrong number of intervention nodes")
    natural = rows[0]["student"]
    terminal(natural, seed)
    require(is_hash(natural["action_hash"]) and is_hash(natural["terminal_hash"]),
            "missing natural action trace or terminal hash")
    require(is_int(natural["trainable_disagreements"], len(rows), natural["decisions"]),
            "invalid natural trajectory disagreement count")

    steps, ids, deltas, transitions = [], set(), [], Counter()
    for row in rows:
        node_id, step, alternate = row["id"], row["step"], row["teacher"]
        require(is_hash(node_id) and node_id not in ids, "invalid or duplicate intervention ID")
        require(is_int(row["seed"]) and row["seed"] == seed and is_int(step, 0, natural["decisions"] - 1),
                "invalid intervention seed or decision number")
        require(is_hash(row["fingerprint"]) and is_hash(alternate["fingerprint"]), "invalid fingerprint")
        require(is_int(row["student_action"]) and is_int(row["teacher_action"])
                and row["student_action"] != row["teacher_action"], "invalid disagreement actions")
        require(row["student"] == natural, "multiple natural trajectories for one seed")
        terminal(row["student"], seed)
        terminal(alternate, seed)
        require(alternate["id"] == node_id and alternate["step"] == step
                and alternate["action"] == row["teacher_action"]
                and alternate["student_action"] == row["student_action"], "intervention pairing mismatch")
        require(all(is_int(alternate[key]) for key in ("step", "action", "student_action")),
                "invalid intervention pairing indices")
        require(alternate["student_sha256"] == parent and alternate["teacher_sha256"] == TEACHER,
                "intervention checkpoint mismatch")
        require(alternate["natural_win"] is natural["win"], "intervention references wrong natural outcome")
        delta = int(alternate["win"]) - int(natural["win"])
        require(type(alternate["delta"]) is int and alternate["delta"] == delta, "terminal delta mismatch")
        ids.add(node_id)
        steps.append(step)
        deltas.append(delta)
        transitions[(natural["win"], alternate["win"])] += 1

    require(steps == sorted(set(steps)), "intervention steps are duplicated or out of order")
    require(receipt["deltas"] == deltas and all(type(x) is int for x in receipt["deltas"]),
            "receipt deltas do not match the paired transitions")
    check_samples(samples_path, rows)
    return provenance, receipt["collector_sha"], ids, natural["win"], transitions


def audit(roots, allow_incomplete, collector_sha):
    seen_ids, seen_seeds, reference = set(), set(), None
    collector_counts = Counter()
    summary = {}
    for model, (parent, seeds) in COHORTS.items():
        root = roots[model]
        require(root.is_dir(), f"missing games directory {root}")
        expected = {str(seed) for seed in seeds if seed != 941110}
        present = {entry.name for entry in root.iterdir()}
        require(present <= expected, f"unexpected {model} game entries: {sorted(present - expected)}")
        missing = sorted(expected - present)
        transitions = Counter()
        wins = 0
        for entry in sorted(present):
            seed = int(entry)
            try:
                provenance, collector, ids, win, pairs = check_game(root / entry, model, seed, parent)
                require(seed not in seen_seeds and not seen_ids.intersection(ids), "reused seed or intervention ID")
                if reference is None:
                    reference = provenance
                require(provenance == reference, "inconsistent host or shared policy provenance")
                require(collector == collector_sha or (collector == BENCHMARK_COLLECTOR and seed in BENCHMARK_SEEDS),
                        "collector SHA-256 mismatch for this seed")
            except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError, pickle.UnpicklingError) as exc:
                raise ValueError(f"{model} seed {seed}: {exc}") from exc
            seen_seeds.add(seed)
            seen_ids.update(ids)
            collector_counts[collector] += 1
            transitions.update(pairs)
            wins += win
        summary[model] = {
            "games": len(present), "expected_games": len(expected), "missing_games": len(missing),
            "first_missing_seeds": missing[:5], "natural_wins": wins, "pairs": transitions.total(),
            "loss_to_loss": transitions[(False, False)], "loss_to_win": transitions[(False, True)],
            "win_to_loss": transitions[(True, False)], "win_to_win": transitions[(True, True)],
        }
    complete = all(group["missing_games"] == 0 for group in summary.values())
    print(json.dumps({"complete": complete, "collector_counts": collector_counts, "cohorts": summary}, indent=2))
    return 0 if complete or allow_incomplete else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratchu", required=True, type=Path, help="ScratchU directory containing seed subdirectories")
    parser.add_argument("--r3", required=True, type=Path, help="R3 directory containing seed subdirectories")
    parser.add_argument("--collector-sha", default=COLLECTOR, help="expected SHA-256 of the production collector")
    parser.add_argument("--allow-incomplete", action="store_true", help="accept missing games during collection")
    args = parser.parse_args()
    if not is_hash(args.collector_sha):
        parser.error("--collector-sha must be a lowercase SHA-256 digest")
    try:
        return audit({"ScratchU": args.scratchu, "R3": args.r3}, args.allow_incomplete, args.collector_sha)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
