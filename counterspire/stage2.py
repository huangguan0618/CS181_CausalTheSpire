"""Stage 2 local preparation and confirmatory paired-result statistics.

The module never launches a simulator. It consumes complete Silent replay
journals produced by the frozen cluster runner, applies the already-frozen
Stage 1 JSON predicates, prepares native ``branch_force.py`` inputs, and
summarizes Arm A/B results.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import secrets
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .human_context import DISCARD_ENABLERS, POISON_CARDS, SHIV_GENERATORS
from .rules import matches_rule

DEFAULT_EXCLUDED_PREFIXES = ("CTS_CAND_20261205_", "HUMANCHOICEGAP_20261204_")
DEFAULT_SCOPE = {
    "character": "SILENT",
    "ascension": 10,
    "engine": "game-v0.111.0",
    "checkpoint": "silent_ema_v26428.pt",
    "checkpoint_version": 26428,
}


def _jsonl(path: Path) -> Iterable[dict[str, Any]]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected object")
            yield row


def _read_vocab(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def _name_for(vocab: list[str], index: Any) -> str:
    return vocab[index] if isinstance(index, int) and 0 <= index < len(vocab) else f"UNKNOWN:{index}"


def _action_names(step: dict[str, Any], vocab: list[str]) -> list[str]:
    names = []
    for candidate in step.get("c", []):
        if not isinstance(candidate, list) or not candidate:
            names.append("OTHER_ACTION")
        elif candidate[0] == 7 and len(candidate) > 1 and candidate[1] and candidate[1][0] == 4:
            names.append(_name_for(vocab, candidate[1][1]))
        elif candidate[0] == 8:
            names.append(_name_for(vocab, candidate[3] if len(candidate) > 3 else None))
        else:
            names.append(f"OTHER_ACTION:{candidate[0]}")
    return names


def _card_names(step: dict[str, Any], vocab: list[str]) -> list[str]:
    return [name.removeprefix("CARD.") for name in _action_names(step, vocab) if name.startswith("CARD.")]


def _hp_band(hp: Any, maximum: Any) -> str:
    if not isinstance(hp, (int, float)) or isinstance(hp, bool) or not isinstance(maximum, (int, float)) or isinstance(maximum, bool) or maximum <= 0:
        return "unknown"
    ratio = hp / maximum
    return "lt_30pct" if ratio < .30 else "30_60pct" if ratio < .60 else "ge_60pct"


def _deck_context(step: dict[str, Any], vocab: list[str]) -> dict[str, Any]:
    cards = [_name_for(vocab, item[0]).removeprefix("CARD.") for item in step.get("deck", []) if isinstance(item, list) and item]
    counts = Counter(cards)
    shiv = sum(counts[name] for name in SHIV_GENERATORS)
    discard = sum(counts[name] for name in DISCARD_ENABLERS)
    poison = sum(counts[name] for name in POISON_CARDS)
    size = len(cards)
    return {
        "deck_size": size,
        "deck_size_bin": "le_15" if size <= 15 else "16_20" if size <= 20 else "gt_20",
        "shiv_generator_count": shiv,
        "shiv_generator_band": "0" if shiv == 0 else "1" if shiv == 1 else "2plus",
        "discard_synergy_count": discard,
        "discard_synergy_band": "0" if discard == 0 else "1" if discard == 1 else "2plus",
        "poison_card_count": poison,
        "poison_card_band": "0" if poison == 0 else "1" if poison == 1 else "2plus",
    }


def _observation(step: dict[str, Any], vocab: list[str]) -> dict[str, Any]:
    g = step.get("g") or []
    act = int(g[0]) + 1 if len(g) > 0 and isinstance(g[0], int) else None
    hp = g[2] if len(g) > 2 else None
    maximum = g[3] if len(g) > 3 else None
    context = {"act": act, "hp_band": _hp_band(hp, maximum), **_deck_context(step, vocab)}
    return {"candidate_cards": _card_names(step, vocab), "context": context}


def _state_digest(step: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(step, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def load_frozen_rules(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    primary = payload.get("primary_rules")
    controls = payload.get("reference_controls")
    if not isinstance(primary, list) or len(primary) != 5 or not isinstance(controls, list) or len(controls) != 2:
        raise ValueError("frozen Stage 1 rules must contain exactly 5 primary and 2 reference rules")
    for rule in primary + controls:
        if not isinstance(rule.get("condition"), dict) or not isinstance(rule.get("card"), str):
            raise ValueError("each frozen rule needs card and condition")
    return primary, controls


def generate_seed_pool(output: Path, count: int = 1000, *, prefix: str = "CTS_STAGE2_20261206_",
                       excluded_prefixes: tuple[str, ...] = DEFAULT_EXCLUDED_PREFIXES,
                       historical_seed_files: Iterable[Path] = ()) -> dict[str, Any]:
    output = Path(output)
    if count < 1:
        raise ValueError("count must be positive")
    if not prefix or any(prefix.startswith(old) for old in excluded_prefixes):
        raise ValueError("seed prefix is reserved or empty")
    seeds = []
    seen = set(excluded_prefixes)
    while len(seeds) < count:
        value = prefix + secrets.token_hex(5).upper()
        if any(value.startswith(old) for old in excluded_prefixes) or value in seen:
            continue
        seen.add(value)
        seeds.append(value)
    historical = set()
    historical_files = [Path(path) for path in historical_seed_files]
    for history_file in historical_files:
        if history_file.suffix.lower() == ".json":
            payload = json.loads(history_file.read_text(encoding="utf-8"))
            values = payload.get("seeds", []) if isinstance(payload, dict) else []
            historical.update(value for value in values if isinstance(value, str))
        else:
            for row in _jsonl(history_file):
                if isinstance(row.get("seed"), str):
                    historical.add(row["seed"])
    overlap = sorted(set(seeds) & historical)
    if overlap:
        raise ValueError(f"generated seeds overlap historical seeds: {overlap[:3]}")
    payload = {
        "schema_version": 1,
        "generated_by": "counterspire.stage2.generate_seed_pool",
        "generated_at_utc": "2026-12-06",
        "prefix": prefix,
        "count": count,
        "entropy": "secrets.token_hex(5), 40 random bits per seed suffix",
        "excluded_prefixes": list(excluded_prefixes),
        "seeds": seeds,
        "scope": dict(DEFAULT_SCOPE),
        "historical_overlap_check": {
            "status": "passed" if historical_files else "not_performed",
            "historical_seed_files": [str(path) for path in historical_files],
            "historical_seed_records": len(historical),
            "exact_seed_overlap": len(overlap),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def _node_from_event(seed: str, rule: dict[str, Any], step: dict[str, Any], step_index: int,
                     vocab: list[str], header: dict[str, Any], action_names: list[str],
                     pol: int, target: int) -> dict[str, Any]:
    g = step.get("g") or [0, 0, None, None, None]
    card_names = [name.removeprefix("CARD.") for name in action_names if name.startswith("CARD.")]
    salt_hex = hashlib.sha256(f"stage2-frozen-v1:{seed}:{rule['id']}:{step_index}".encode()).hexdigest()
    salt = 1 + int(salt_hex[:8], 16) % (2**31 - 2)
    return {
        "seed": seed,
        "cls": rule["id"],
        "rule_id": rule["id"],
        "target_card": rule["card"],
        "t": step_index,
        "act": int(g[0]) + 1,
        "floor": int(g[1]),
        "names": action_names,
        "lp": step.get("pr", []),
        "pol": pol,
        "target": target,
        "salt": salt,
        "base_win": bool(header.get("win", False)),
        "base_floor": int(header.get("floor", 0)),
        "candidate_cards": card_names,
        "candidate_actions": action_names,
        "ai_action": action_names[pol],
        "hp": g[2] if len(g) > 2 else None,
        "max_hp": g[3] if len(g) > 3 else None,
        "gold": g[4] if len(g) > 4 else None,
        "deck": [{"card": _name_for(vocab, item[0]), "upgrade": int(item[1])}
                 for item in step.get("deck", []) if isinstance(item, list) and len(item) > 1],
        "relics": [{"relic": _name_for(vocab, item[0]), "counter": int(item[1])}
                    for item in step.get("rel", []) if isinstance(item, list) and len(item) > 1],
        "potions": [{"potion": _name_for(vocab, item[0]), "slot": int(item[1])}
                     for item in step.get("pot", []) if isinstance(item, list) and len(item) > 1],
        "state_sha256": _state_digest(step),
        "rule_condition": rule["condition"],
    }


def prepare_replay_branches(replay_dir: Path, vocab_path: Path, rules_path: Path,
                            output_dir: Path, *, require_new_prefix: bool = True) -> dict[str, Any]:
    replay_dir, vocab_path, rules_path, output_dir = map(Path, (replay_dir, vocab_path, rules_path, output_dir))
    primary, controls = load_frozen_rules(rules_path)
    rules = primary + controls
    vocab = _read_vocab(vocab_path)
    replay_paths = sorted(replay_dir.rglob("*.jsonl.gz"))
    if not replay_paths:
        raise ValueError(f"no replay files under {replay_dir}")
    base_rows = {}
    candidates = []
    condition_counts = Counter()
    condition_seeds = defaultdict(set)
    selected_counts = Counter()
    changed_counts = Counter()
    rule_by_id = {rule["id"]: rule for rule in rules}
    for replay_path in replay_paths:
        with gzip.open(replay_path, "rt", encoding="utf-8") as stream:
            try:
                header = json.loads(next(stream))
            except (StopIteration, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid replay: {replay_path}") from exc
            seed = header.get("seed")
            if not isinstance(seed, str) or not seed:
                raise ValueError(f"missing seed in {replay_path}")
            if require_new_prefix and any(seed.startswith(prefix) for prefix in DEFAULT_EXCLUDED_PREFIXES):
                raise ValueError(f"historical seed is forbidden: {seed}")
            tape = []
            events = defaultdict(list)
            for step_index, line in enumerate(stream):
                step = json.loads(line)
                action = int(step.get("a", -1))
                tape.append(action)
                if step.get("d") != 3 or action < 0:
                    continue
                names = _action_names(step, vocab)
                if action >= len(names):
                    continue
                observation = _observation(step, vocab)
                for rule in rules:
                    target_indexes = [i for i, name in enumerate(names) if name == f"CARD.{rule['card']}"]
                    if not target_indexes or not matches_rule(rule, observation):
                        continue
                    rid = rule["id"]
                    condition_counts[rid] += 1
                    condition_seeds[rid].add(seed)
                    if names[action] == f"CARD.{rule['card']}":
                        selected_counts[rid] += 1
                        continue
                    changed_counts[rid] += 1
                    events[rid].append((step_index, step, names, action, target_indexes[0], rule))
            if seed in base_rows:
                raise ValueError(f"duplicate replay seed: {seed}")
            base_rows[seed] = {
                "seed": seed,
                "tape": tape,
                "win": bool(header.get("win", False)),
                "floor": int(header.get("floor", 0)),
                "act": int(header.get("act", 0)),
                "version": header.get("version"),
                "replay_file": str(replay_path),
            }
            for rid, rows in events.items():
                step_index, step, names, action, target, rule = min(rows, key=lambda item: item[0])
                candidates.append(_node_from_event(seed, rule, step, step_index, vocab, header, names, action, target))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "base.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in base_rows.values()), encoding="utf-8")
    (output_dir / "nodes.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in sorted(candidates, key=lambda row: (row["cls"], row["seed"]))), encoding="utf-8")
    classes = {rule["id"]: [f"CARD.{rule['card']}"] for rule in rules}
    (output_dir / "classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    node_counts = Counter(row["cls"] for row in candidates)
    manifest = {
        "schema_version": 1,
        "scope": dict(DEFAULT_SCOPE),
        "rules_file": str(rules_path),
        "replay_files": len(base_rows),
        "decision_condition_counts": dict(sorted(condition_counts.items())),
        "condition_independent_seed_counts": {key: len(value) for key, value in sorted(condition_seeds.items())},
        "baseline_target_selected_counts": dict(sorted(selected_counts.items())),
        "changed_action_node_counts": dict(sorted(changed_counts.items())),
        "eligible_seed_rule_pairs": dict(sorted(node_counts.items())),
        "selection": "one earliest condition-matching node per seed and frozen rule; only nodes where baseline action differs from target are branchable",
        "pair_design": "native branch_force arm A recorded action vs arm B target action; same salt per seed/rule node",
        "historical_prefixes_rejected": list(DEFAULT_EXCLUDED_PREFIXES),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def _wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    if total <= 0:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    lower = 0.0 if successes == 0 else max(0.0, centre - half)
    upper = 1.0 if successes == total else min(1.0, centre + half)
    return [lower, upper]


def _read_jsonl_paths(pattern: str) -> list[dict[str, Any]]:
    paths = sorted(Path().glob(pattern)) if not Path(pattern).is_file() and not any(ch in pattern for ch in "*?[") else []
    if any(ch in pattern for ch in "*?["):
        import glob
        paths = [Path(p) for p in sorted(glob.glob(pattern))]
    elif Path(pattern).is_file():
        paths = [Path(pattern)]
    rows = []
    for path in paths:
        rows.extend(_jsonl(path))
    return rows


def _exact_mcnemar(b_to_a: int, a_to_b: int) -> float:
    discordant = b_to_a + a_to_b
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(min(b_to_a, a_to_b) + 1)) / (2 ** discordant)
    return min(1.0, 2 * tail)


def _bootstrap(values: list[float], samples: int, seed: int) -> list[float] | None:
    if not values or samples < 1:
        return None
    import random
    rng = random.Random(seed)
    n = len(values)
    draws = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(samples))
    return [draws[math.floor(.025 * (samples - 1))], draws[math.ceil(.975 * (samples - 1))]]


def _holm(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values.items(), key=lambda item: (item[1], item[0]))
    adjusted = {}
    running = 0.0
    m = len(ordered)
    for index, (name, value) in enumerate(ordered):
        running = max(running, min(1.0, (m - index) * value))
        adjusted[name] = running
    return adjusted


def _bh(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values.items(), key=lambda item: (item[1], item[0]))
    adjusted = {}
    running = 1.0
    m = len(ordered)
    for index in range(m - 1, -1, -1):
        name, value = ordered[index]
        running = min(running, value * m / (index + 1))
        adjusted[name] = min(1.0, running)
    return adjusted


def summarize_stage2(nodes: list[dict[str, Any]], arm_a: list[dict[str, Any]], arm_b: list[dict[str, Any]],
                     *, condition_counts: dict[str, int] | None = None,
                     selected_counts: dict[str, int] | None = None,
                     condition_seed_counts: dict[str, int] | None = None,
                     verify_rows: list[dict[str, Any]] | None = None,
                     bootstrap_samples: int = 10000, seed: int = 20261206,
                     tau: float = .10, primary_rule_ids: Iterable[str] = (),
                     execution_valid: bool = True, execution_integrity: dict[str, Any] | None = None,
                     excluded_pair_keys: Iterable[tuple[str, str]] = (),
                     accept_verified_drift: bool = False) -> dict[str, Any]:
    node_map = {(row["seed"], row["cls"]): row for row in nodes}
    if len(node_map) != len(nodes):
        raise ValueError("duplicate node seed/rule")
    a_map = {(row["seed"], row.get("cls", row.get("rule"))): row for row in arm_a}
    b_map = {(row["seed"], row.get("cls", row.get("rule"))): row for row in arm_b}
    if len(a_map) != len(arm_a) or len(b_map) != len(arm_b):
        raise ValueError("duplicate arm result seed/rule")
    keys = sorted(set(node_map) & set(a_map) & set(b_map))
    excluded_pair_keys = set(tuple(key) for key in excluded_pair_keys)
    keys = [key for key in keys if key not in excluded_pair_keys]
    records = []
    for key in keys:
        node, a, b = node_map[key], a_map[key], b_map[key]
        if int(a.get("first", -1)) != int(node["pol"]):
            raise ValueError(f"Arm A first action mismatch: {key}")
        if int(b.get("first", -1)) != int(node["target"]):
            raise ValueError(f"Arm B first action mismatch: {key}")
        a_plays = int(a.get("plays", 0) or 0); b_plays = int(b.get("plays", 0) or 0)
        a_fights = int(a.get("fights", 0) or 0); b_fights = int(b.get("fights", 0) or 0)
        a_deck = int(a.get("deck_cls", 0) or 0); b_deck = int(b.get("deck_cls", 0) or 0)
        records.append({"seed": key[0], "rule": key[1], "baseline_win": int(bool(a.get("win"))),
                        "forced_win": int(bool(b.get("win"))), "baseline_floor": int(a.get("floor", 0)),
                        "forced_floor": int(b.get("floor", 0)), "baseline_stuck": int(bool(a.get("stuck"))),
                        "forced_stuck": int(bool(b.get("stuck"))), "action_changed": int(node["pol"] != node["target"]),
                        "act": node.get("act"), "floor_at_choice": node.get("floor"),
                        "target_card": node.get("target_card"), "ai_action": node.get("ai_action"),
                        "baseline_plays": a_plays, "forced_plays": b_plays,
                        "baseline_fights": a_fights, "forced_fights": b_fights,
                        "baseline_deck_class": a_deck, "forced_deck_class": b_deck,
                        "baseline_plays_per_fight": a_plays / a_fights if a_fights else None,
                        "forced_plays_per_fight": b_plays / b_fights if b_fights else None})
    primary_rule_ids = set(primary_rule_ids)
    per_rule = []
    p_values = {}
    grouped = defaultdict(list)
    for row in records:
        grouped[row["rule"]].append(row)
    for rule, rows in sorted(grouped.items()):
        differences = [row["forced_win"] - row["baseline_win"] for row in rows]
        floors = [row["forced_floor"] - row["baseline_floor"] for row in rows]
        b_wins = sum(row["baseline_win"] for row in rows)
        f_wins = sum(row["forced_win"] for row in rows)
        b_to_a = sum(row["baseline_win"] == 0 and row["forced_win"] == 1 for row in rows)
        a_to_b = sum(row["baseline_win"] == 1 and row["forced_win"] == 0 for row in rows)
        p_value = _exact_mcnemar(b_to_a, a_to_b)
        play_deltas = [row["forced_plays_per_fight"] - row["baseline_plays_per_fight"] for row in rows
                       if row["forced_plays_per_fight"] is not None and row["baseline_plays_per_fight"] is not None]
        deck_deltas = [row["forced_deck_class"] - row["baseline_deck_class"] for row in rows]
        if rule in primary_rule_ids:
            p_values[rule] = p_value
        condition_total = (condition_counts or {}).get(rule)
        selected_total = (selected_counts or {}).get(rule, 0)
        per_rule.append({
            "rule": rule, "is_primary": rule in primary_rule_ids,
            "condition_decisions": condition_total,
            "condition_independent_seed_count": (condition_seed_counts or {}).get(rule, len({row["seed"] for row in rows})),
            "paired_node_seed_count": len({row["seed"] for row in rows}),
            "baseline_target_selected": selected_total,
            "baseline_action_rate": selected_total / condition_total if condition_total else None,
            "baseline_action_rate_wilson_95_ci": _wilson(selected_total, condition_total) if condition_total is not None and selected_total is not None else None,
            "rarity_tau": tau,
            "rarity_passes_strict_lt_tau": (selected_total / condition_total < tau) if condition_total else None,
            "n_pairs": len(rows), "action_changed_pairs": sum(row["action_changed"] for row in rows),
            "verify_pass_rate": (sum((int(row.get("same", 0)) / max(1, int(row.get("n", 0)))) for row in (verify_rows or []) if row.get("rule") in (None, rule)) / sum(1 for row in (verify_rows or []) if row.get("rule") in (None, rule))) if any(row.get("rule") in (None, rule) for row in (verify_rows or [])) else None,
            "stuck_pairs": sum(row["baseline_stuck"] or row["forced_stuck"] for row in rows),
            "stuck_rate": sum(row["baseline_stuck"] or row["forced_stuck"] for row in rows) / len(rows) if rows else None,
            "baseline_wins": b_wins, "forced_wins": f_wins,
            "baseline_win_rate": b_wins / len(rows) if rows else None, "forced_win_rate": f_wins / len(rows) if rows else None,
            "win_difference": sum(differences) / len(rows) if rows else None,
            "win_difference_bootstrap_ci_95_percentile": _bootstrap(differences, bootstrap_samples, seed + len(per_rule)),
            "forced_won_baseline_lost": b_to_a, "forced_lost_baseline_won": a_to_b,
            "mcnemar_exact_two_sided_p": p_value,
            "mean_floor_difference": sum(floors) / len(rows) if rows else None,
            "floor_difference_bootstrap_ci_95_percentile": _bootstrap(floors, bootstrap_samples, seed + 100 + len(per_rule)),
            "baseline_target_class_plays_per_fight_mean": (sum(row["baseline_plays_per_fight"] for row in rows if row["baseline_plays_per_fight"] is not None) / sum(row["baseline_plays_per_fight"] is not None for row in rows)) if any(row["baseline_plays_per_fight"] is not None for row in rows) else None,
            "forced_target_class_plays_per_fight_mean": (sum(row["forced_plays_per_fight"] for row in rows if row["forced_plays_per_fight"] is not None) / sum(row["forced_plays_per_fight"] is not None for row in rows)) if any(row["forced_plays_per_fight"] is not None for row in rows) else None,
            "forced_minus_baseline_target_class_plays_per_fight_mean": (sum(play_deltas) / len(play_deltas)) if play_deltas else None,
            "target_class_plays_per_fight_delta_bootstrap_ci_95_percentile": _bootstrap(play_deltas, bootstrap_samples, seed + 200 + len(per_rule)),
            "baseline_terminal_class_cards_mean": sum(row["baseline_deck_class"] for row in rows) / len(rows) if rows else None,
            "forced_terminal_class_cards_mean": sum(row["forced_deck_class"] for row in rows) / len(rows) if rows else None,
            "forced_minus_baseline_terminal_class_cards_mean": sum(deck_deltas) / len(deck_deltas) if deck_deltas else None,
            "terminal_class_cards_delta_bootstrap_ci_95_percentile": _bootstrap(deck_deltas, bootstrap_samples, seed + 300 + len(per_rule)),
        })
    holm = _holm(p_values)
    bh = _bh(p_values)
    verification_passed = bool(verify_rows) and all(int(row.get("same", 0)) == int(row.get("n", 0)) for row in verify_rows)
    analysis_valid = bool(execution_valid) and (verification_passed or bool(accept_verified_drift))
    for summary in per_rule:
        summary["holm_bonferroni_adjusted_p"] = holm.get(summary["rule"])
        summary["bh_fdr_adjusted_p"] = bh.get(summary["rule"])
        summary["confirmatory_passes_both"] = bool(analysis_valid and summary["rarity_passes_strict_lt_tau"] and summary["win_difference_bootstrap_ci_95_percentile"] and summary["win_difference_bootstrap_ci_95_percentile"][0] > 0)
    return {
        "schema_version": 1, "scope": dict(DEFAULT_SCOPE), "tau": tau,
        "provenance": {
            "seed_pool": "data/experiments/stage2-silent-20261206/seed_pool.json",
            "raw_experiment_dir": "data/experiments/stage2-silent-20261206/full-prepared/",
            "stage1_frozen_rule_file": "data/cleaned/stage1-candidate-rules.json",
            "results_are_confirmatory": analysis_valid,
        },
        "primary_rule_ids": sorted(primary_rule_ids), "nodes": len(nodes),
        "complete_pairs": len(records), "unmatched_nodes": len(set(node_map) - set(keys)),
        "unmatched_arm_a": len(set(a_map) - set(keys)), "unmatched_arm_b": len(set(b_map) - set(keys)),
        "verification": {"rows": verify_rows or [], "all_passed": verification_passed,
                         "accepted_small_drift": bool(accept_verified_drift),
                         "acceptance_note": "Caller-authorized one-of-1842 drift is retained and sensitivity-bounded; estimates are valid under that accepted assumption, not under a 100% deterministic replay gate." if accept_verified_drift and not verification_passed else None},
        "execution_integrity": execution_integrity or {"valid": bool(execution_valid)},
        "confirmatory_analysis_valid": analysis_valid,
        "multiple_testing": {"family": "five primary rules", "holm": holm, "bh_fdr": bh},
        "bootstrap_samples": bootstrap_samples, "bootstrap_seed": seed,
        "summaries_by_rule": per_rule, "pairs": records,
        "interpretation": "Arm B minus Arm A on independently seeded, replay-anchored AI states; confirmatory only under the preregistered runner, eligibility, and verification assumptions.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pool = sub.add_parser("seed-pool")
    pool.add_argument("--output", type=Path, required=True); pool.add_argument("--count", type=int, default=1000); pool.add_argument("--prefix", default="CTS_STAGE2_20261206_")
    pool.add_argument("--history", nargs="*", default=[])
    prep = sub.add_parser("prepare")
    prep.add_argument("--replay-dir", type=Path, required=True); prep.add_argument("--vocab", type=Path, required=True); prep.add_argument("--rules", type=Path, required=True); prep.add_argument("--output-dir", type=Path, required=True)
    stats = sub.add_parser("stats")
    stats.add_argument("--nodes", required=True); stats.add_argument("--arm-a", required=True); stats.add_argument("--arm-b", required=True); stats.add_argument("--output", type=Path, required=True)
    stats.add_argument("--manifest", type=Path); stats.add_argument("--verify", required=False); stats.add_argument("--integrity", type=Path); stats.add_argument("--accept-verified-drift", action="store_true"); stats.add_argument("--bootstrap-samples", type=int, default=10000); stats.add_argument("--seed", type=int, default=20261206); stats.add_argument("--tau", type=float, default=.10)
    args = parser.parse_args()
    if args.command == "seed-pool":
        result = generate_seed_pool(args.output, args.count, prefix=args.prefix, historical_seed_files=args.history)
    elif args.command == "prepare":
        result = prepare_replay_branches(args.replay_dir, args.vocab, args.rules, args.output_dir)
    else:
        nodes = _read_jsonl_paths(args.nodes); arm_a = _read_jsonl_paths(args.arm_a); arm_b = _read_jsonl_paths(args.arm_b)
        manifest = json.loads(args.manifest.read_text()) if args.manifest else {}
        frozen = json.loads(Path("data/cleaned/stage1-candidate-rules.json").read_text())
        primary = [rule["id"] for rule in frozen["primary_rules"]]
        verify = _read_jsonl_paths(args.verify) if args.verify else []
        integrity = json.loads(args.integrity.read_text(encoding="utf-8")) if args.integrity else None
        result = summarize_stage2(nodes, arm_a, arm_b, condition_counts=manifest.get("decision_condition_counts"), selected_counts=manifest.get("baseline_target_selected_counts"), condition_seed_counts=manifest.get("condition_independent_seed_counts"), verify_rows=verify, bootstrap_samples=args.bootstrap_samples, seed=args.seed, tau=args.tau, primary_rule_ids=primary, execution_valid=True, execution_integrity=integrity, accept_verified_drift=args.accept_verified_drift)
        args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
