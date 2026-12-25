"""Discovery-only raw-log state audit and provisional pre-node features.

This module deliberately reads only the supplied Discovery decisions and the
raw records whose run_hash occurs in that file. Reconstructed deck features are
forward simulations from the A10 Silent starter loadout, not engine snapshots.
"""

import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from .silent_player_dataset import TARGET_BUILDS, _scope_exclusion, iter_runs, _run_result
from .dataset_split import DEFAULT_SEED, _assign_group, _group_key

STARTER_DECK = (
    ["STRIKE_SILENT"] * 5 + ["DEFEND_SILENT"] * 5
    + ["NEUTRALIZE", "SURVIVOR", "ASCENDERS_BANE"]
)
STARTER_RELICS = ("RING_OF_THE_SNAKE",)

# Inventory counts of these cards are deliberately separate from a qualitative
# claim that a full archetype exists. Update lists only in a versioned protocol.
SHIV_GENERATORS = {
    "BLADE_DANCE", "CLOAK_AND_DAGGER", "INFINITE_BLADES", "HIDDEN_DAGGERS",
    "PHANTOM_BLADES",
}
SHIV_PAYOFFS = {"ACCURACY", "FINISHER"}
# Explicit discard actions, cross-checked against Spire Codex's public card
# definitions (`/api/cards`) and local vocab-v01110.txt. Backflip only gains
# Block/draws cards; Reflex and Tactician benefit when discarded but do not
# themselves discard; Survivor does discard but is a universal starter card,
# so it is excluded from package counts (the per-run starter copy is removed).
# Hidden Daggers and Storm of Steel are included because their descriptions
# explicitly discard cards. This is a mechanics inventory, not every card that
# mentions a discard pile.
DISCARD_ENABLERS = {
    "ACROBATICS", "CALCULATED_GAMBLE", "DAGGER_THROW", "HIDDEN_DAGGERS",
    "PREPARED", "SCRAPE", "SHADOW_STEP", "STORM_OF_STEEL",
    "TOOLS_OF_THE_TRADE",
}

POISON_CARDS = {
    "BOUNCING_FLASK", "BUBBLE_BUBBLE", "CRUELTY", "DEADLY_POISON",
    "ENVENOM", "NOXIOUS_FUMES", "OUTBREAK", "POISONED_STAB",
    "SNAKEBITE",
}
AUDITED_FIELDS = (
    "cards_gained", "cards_removed", "cards_transformed", "upgraded_cards",
    "bought_colorless", "bought_relics", "relic_choices", "current_hp",
    "max_hp", "current_gold",
)


def _identifier(value, keys=("id", "card", "relic", "choice")):
    if isinstance(value, str):
        name = value
    elif isinstance(value, dict):
        name = next((value.get(key) for key in keys if isinstance(value.get(key), str)), None)
    else:
        name = None
    if not name:
        return None
    return name.split(".", 1)[1] if name.startswith(("CARD.", "RELIC.")) else name


def _upgrade(value):
    if not isinstance(value, dict):
        return 0
    for key in ("current_upgrade_level", "upgrade_level", "upgrade"):
        v = value.get(key)
        if isinstance(v, int) and not isinstance(v, bool):
            return max(0, v)
    return 0


def _cards(value):
    if value is None:
        return []
    if isinstance(value, (str, dict)):
        value = [value]
    if not isinstance(value, list):
        return []
    result = []
    for item in value:
        card_id = _identifier(item, ("id", "card"))
        if card_id:
            result.append((card_id, _upgrade(item)))
    return result


def _relics(value):
    if value is None:
        return []
    if isinstance(value, (str, dict)):
        value = [value]
    if not isinstance(value, list):
        return []
    result = []
    for item in value:
        relic_id = _identifier(item, ("id", "relic", "choice"))
        if relic_id:
            result.append(relic_id)
    return result


def _starter_deck():
    return Counter((card, 0) for card in STARTER_DECK)


def _add_card(deck, card):
    if card:
        deck[card] += 1


def _remove_card(deck, card):
    card_id, level = card
    exact = (card_id, level)
    if deck.get(exact, 0):
        deck[exact] -= 1
        if deck[exact] <= 0:
            del deck[exact]
        return True
    candidates = sorted(k for k, n in deck.items() if k[0] == card_id and n > 0)
    if candidates:
        key = candidates[0]
        deck[key] -= 1
        if deck[key] <= 0:
            del deck[key]
        return True
    return False


def _apply_card_events(deck, stats, event_counts):
    """Apply aggregate node deltas; return parse/matching warning labels."""
    warnings = []
    gained = _cards(stats.get("cards_gained"))
    bought_colorless = _cards(stats.get("bought_colorless"))
    removed = _cards(stats.get("cards_removed"))
    event_counts["cards_gained_entries"] += len(gained)
    event_counts["cards_removed_entries"] += len(removed)
    for card in removed:
        if not _remove_card(deck, card):
            warnings.append("removed_card_not_in_forward_inventory")
    removed_ids = Counter(card_id for card_id, _ in removed)
    transforms = stats.get("cards_transformed")
    if transforms is not None:
        transforms = transforms if isinstance(transforms, list) else [transforms]
        for change in transforms:
            if not isinstance(change, dict):
                warnings.append("unparsed_transform_record")
                continue
            original = _cards(change.get("original_card"))
            final = _cards(change.get("final_card"))
            if not original or not final:
                warnings.append("unparsed_transform_record")
                continue
            original_id = original[0][0]
            if removed_ids[original_id]:
                removed_ids[original_id] -= 1
            elif not _remove_card(deck, original[0]):
                warnings.append("transformed_original_not_in_forward_inventory")
            _add_card(deck, final[0])
            event_counts["transform_entries"] += 1
    # Some exports list a purchased colorless card both as bought_colorless
    # and cards_gained. Merge by per-card maximum rather than double-counting.
    merged_gains = Counter(gained)
    gained_by_id = Counter()
    bought_by_id = Counter()
    for (card_id, _), amount in merged_gains.items():
        gained_by_id[card_id] += amount
    for card_id, _ in bought_colorless:
        bought_by_id[card_id] += 1
    for card_id, amount in bought_by_id.items():
        missing = max(0, amount - gained_by_id[card_id])
        if missing:
            merged_gains[(card_id, 0)] += missing
    event_counts["bought_colorless_entries"] += len(bought_colorless)
    if stats.get("bought_colorless") not in (None, [], {}, "") and not bought_colorless:
        warnings.append("unparsed_bought_colorless")
    for card, amount in merged_gains.items():
        for _ in range(amount):
            _add_card(deck, card)

    upgrades = stats.get("upgraded_cards")
    if upgrades is not None:
        upgrades = upgrades if isinstance(upgrades, list) else [upgrades]
        for upgrade in upgrades:
            card_id = _identifier(upgrade, ("id", "card"))
            if not card_id:
                warnings.append("unparsed_upgrade_record")
                continue
            explicit = _upgrade(upgrade)
            candidates = sorted(
                (key for key, count in deck.items() if key[0] == card_id and count),
                key=lambda key: (key[1], key[0]),
            )
            if not candidates:
                warnings.append("upgraded_card_not_in_forward_inventory")
                continue
            old = candidates[0]
            deck[old] -= 1
            if deck[old] <= 0:
                del deck[old]
            _add_card(deck, (card_id, explicit if explicit > old[1] else old[1] + 1))
            event_counts["upgrade_entries"] += 1
    return warnings


def _apply_relic_events(relics, stats, event_counts):
    warnings = []
    choices = stats.get("relic_choices")
    if choices is not None:
        choices = choices if isinstance(choices, list) else [choices]
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            picked = choice.get("was_picked") is True or choice.get("was_chosen") is True
            if picked:
                relic_id = _identifier(choice, ("choice", "id", "relic"))
                if relic_id:
                    relics.append(relic_id)
                    event_counts["relic_choice_picks"] += 1
                else:
                    warnings.append("unparsed_picked_relic_choice")
    bought = stats.get("bought_relics")
    if bought is not None:
        parsed = _relics(bought)
        if not parsed and bought:
            warnings.append("unparsed_bought_relics")
        for relic_id in parsed:
            if relic_id not in relics:
                relics.append(relic_id)
                event_counts["bought_relic_entries"] += 1
    for field in ("relics_removed", "relics_lost"):
        value = stats.get(field)
        if value is not None:
            for relic_id in _relics(value):
                if relic_id in relics:
                    relics.remove(relic_id)
                else:
                    warnings.append("removed_relic_not_in_forward_inventory")
    return warnings


def _inventory_counter(value, card=True):
    if card:
        return Counter(_cards(value))
    return Counter(_relics(value))


def _inventory_equal(a, b):
    return +a == +b


def _start_sort_key(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (0, float(value))
    if isinstance(value, str):
        try:
            return (0, datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp())
        except (ValueError, OverflowError):
            return (1, value)
    return (2, "")


def _hp_band(hp, maximum):
    if not isinstance(hp, (int, float)) or not isinstance(maximum, (int, float)) or maximum <= 0:
        return "unknown"
    ratio = hp / maximum
    if ratio < 0.30:
        return "lt_30pct"
    if ratio < 0.60:
        return "30_60pct"
    return "ge_60pct"


def _count_components(deck):
    counts = Counter()
    for (card, _), amount in deck.items():
        counts[card] += amount
    shiv = sum(counts[x] for x in SHIV_GENERATORS)
    discard = sum(counts[x] for x in DISCARD_ENABLERS)
    poison = sum(counts[x] for x in POISON_CARDS)
    return {
        "deck_size": sum(deck.values()),
        "shiv_generator_count": shiv,
        "shiv_payoff_count": sum(counts[x] for x in SHIV_PAYOFFS),
        "discard_synergy_count": discard,
        "poison_card_count": poison,
        "deck_size_bin": "le_15" if sum(deck.values()) <= 15 else "16_20" if sum(deck.values()) <= 20 else "gt_20",
        "shiv_generator_band": "0" if shiv == 0 else "1" if shiv == 1 else "2plus",
        "discard_synergy_band": "0" if discard == 0 else "1" if discard == 1 else "2plus",
        "poison_card_band": "0" if poison == 0 else "1" if poison == 1 else "2plus",
    }


def _player_history(records_by_token):
    """Prior completed-run win rates from Discovery target runs only."""
    result = {}
    for token, records in records_by_token.items():
        records.sort(key=lambda row: (_start_sort_key(row.get("start_time")), row["run_id"]))
        prior_n = prior_wins = 0
        for row in records:
            if prior_n >= 3:
                rate = prior_wins / prior_n
                band = "lt_33pct" if rate < 1 / 3 else "33_67pct" if rate <= 2 / 3 else "gt_67pct"
            else:
                rate, band = None, "insufficient_history"
            result[row["run_id"]] = {"prior_run_count": prior_n, "prior_win_rate": rate, "player_history_band": band}
            if row.get("run_result") in ("win", "loss"):
                prior_n += 1
                prior_wins += int(row["run_result"] == "win")
    return result


def audit_discovery_context(raw_inputs, discovery_decisions_path, *, target_builds=TARGET_BUILDS,
                            output_path=None, replay_probe=None):
    """Audit raw Discovery runs and return a report plus provisional row features."""
    with Path(discovery_decisions_path).open(encoding="utf-8") as decision_handle:
        discovery_rows = [json.loads(line) for line in decision_handle if line.strip()]
    wanted = {row.get("run_id") for row in discovery_rows if isinstance(row.get("run_id"), str) and row.get("run_id")}
    decision_map = defaultdict(list)
    for row in discovery_rows:
        key = (row.get("run_id"), row.get("act"), row.get("map_point_index_in_act"))
        decision_map[key].append(row)

    field_stats = {name: {"nodes_present": 0, "nodes_nonempty": 0} for name in AUDITED_FIELDS}
    event_counts = Counter()
    target_ids_seen = set()
    seen_raw_hashes = set()
    run_records = {}
    feature_by_node = {}
    final = Counter()
    all_node_count = 0
    matching_decisions = 0
    decision_selected_in_same_node_gain = 0
    decision_selected_matches_candidate = 0
    exact = Counter()
    mismatch_reasons = Counter()
    floor_one = {"deck_entries": 0, "deck_entries_missing_floor": 0, "relic_entries": 0, "relic_entries_missing_floor": 0}
    outcome_exact = defaultdict(Counter)
    decision_features = {}

    for raw_path in raw_inputs:
        for source_line, run in iter_runs(raw_path):
            run_hash = run.get("run_hash")
            if not isinstance(run_hash, str) or not run_hash or run_hash in seen_raw_hashes:
                continue
            seen_raw_hashes.add(run_hash)
            if _scope_exclusion(run, set(target_builds)):
                continue
            group_key, _ = _group_key(run_hash, run.get("player_token"))
            if _assign_group(group_key, DEFAULT_SEED) != "discovery":
                continue
            target_ids_seen.add(run_hash)
            players = run.get("players")
            if not isinstance(players, list) or len(players) != 1 or not isinstance(players[0], dict):
                mismatch_reasons["player_record_not_single_object"] += 1
                continue
            player = players[0]
            final_deck = _inventory_counter(player.get("deck"), card=True)
            final_relics = _inventory_counter(player.get("relics"), card=False)
            for entry in player.get("deck") or []:
                if isinstance(entry, dict):
                    floor_one["deck_entries"] += int(entry.get("floor_added_to_deck") == 1)
                    floor_one["deck_entries_missing_floor"] += int(not isinstance(entry.get("floor_added_to_deck"), int))
            for entry in player.get("relics") or []:
                if isinstance(entry, dict):
                    floor_one["relic_entries"] += int(entry.get("floor_added_to_deck") == 1)
                    floor_one["relic_entries_missing_floor"] += int(not isinstance(entry.get("floor_added_to_deck"), int))

            deck = _starter_deck()
            relics = list(STARTER_RELICS)
            run_warnings = Counter()
            node_index = 0
            current_history = run.get("map_point_history") or []
            for act, history in enumerate(current_history, 1):
                if not isinstance(history, list):
                    continue
                for map_index, node in enumerate(history, 1):
                    node_index += 1
                    if not isinstance(node, dict):
                        continue
                    stats_rows = node.get("player_stats") or []
                    if len(stats_rows) == 1 and isinstance(stats_rows[0], dict):
                        stats = stats_rows[0]
                    else:
                        player_id = player.get("id")
                        stats = next((s for s in stats_rows if isinstance(s, dict) and s.get("player_id") == player_id), None)
                        if stats is None:
                            stats = {}
                            run_warnings["player_stats_missing_or_ambiguous"] += 1
                    all_node_count += 1
                    for field in AUDITED_FIELDS:
                        if field in stats:
                            field_stats[field]["nodes_present"] += 1
                            if stats[field] not in (None, [], {}, ""):
                                field_stats[field]["nodes_nonempty"] += 1
                    for field in ("cards_gained", "cards_removed", "cards_transformed", "upgraded_cards", "bought_colorless", "bought_relics", "relic_choices"):
                        if stats.get(field) not in (None, [], {}, ""):
                            event_counts[field + "_nodes"] += 1

                    key = (run_hash, act, map_index)
                    if key in decision_map:
                        pre_features = _count_components(deck)
                        if run_warnings:
                            # Do not use a deck state after an unparsed earlier mutation.
                            for field in ("deck_size", "shiv_generator_count", "shiv_payoff_count",
                                          "discard_synergy_count", "poison_card_count", "deck_size_bin",
                                          "shiv_generator_band", "discard_synergy_band", "poison_card_band"):
                                pre_features[field] = None
                        current_hp = stats.get("current_hp")
                        maximum_hp = stats.get("max_hp")
                        pre_features.update({
                            "act": act,
                            "room_type": _room_type(node),
                            "hp_band": _hp_band(current_hp, maximum_hp),
                            "hp_ratio_observed": current_hp / maximum_hp if isinstance(current_hp, (int, float)) and isinstance(maximum_hp, (int, float)) and maximum_hp else None,
                            "hp_timing_status": "map-point snapshot; relation to card choice unverified",
                            "prestate_method": "canonical A10 Silent starter plus prior map-point event deltas",
                            "prestate_parse_warnings_before_node": sum(run_warnings.values()),
                            "prestate_has_parser_warning": bool(run_warnings),
                            "prestate_deck_features_usable": not bool(run_warnings),
                        })
                        feature_by_node[key] = pre_features
                        for row in decision_map[key]:
                            matching_decisions += 1
                            choices = row.get("candidate_cards") or []
                            selected = row.get("action")
                            decision_selected_matches_candidate += int(selected in choices)
                            same_node_gained = _cards(stats.get("cards_gained"))
                            decision_selected_in_same_node_gain += int(selected and any(card_id == selected for card_id, _ in same_node_gained))
                            d = dict(row)
                            d["context"] = dict(pre_features)
                            token = run.get("player_token")
                            d["cluster_id"] = "token:" + str(token) if token is not None and str(token).strip() else "run:" + str(run_hash)
                            decision_features[row.get("decision_id")] = d

                    # Apply all current-node changes only after capturing the state
                    # used for a decision on this node.
                    run_warnings.update(_apply_card_events(deck, stats, event_counts))
                    run_warnings.update(_apply_relic_events(relics, stats, event_counts))

            target_deck_ids = Counter(card for (card, _), count in final_deck.items() for _ in range(count))
            recon_deck_ids = Counter(card for (card, _), count in deck.items() for _ in range(count))
            deck_exact = _inventory_equal(deck, final_deck)
            deck_ids_exact = recon_deck_ids == target_deck_ids
            relic_exact = Counter(relics) == final_relics
            both_exact = deck_exact and relic_exact
            result = _run_result(run)
            completed = run.get("was_abandoned") is False and type(run.get("win")) is bool
            exact["runs_total"] += 1
            exact["deck_id_exact"] += int(deck_ids_exact)
            exact["deck_id_upgrade_exact"] += int(deck_exact)
            exact["relic_exact"] += int(relic_exact)
            exact["deck_and_relic_exact"] += int(both_exact)
            exact["ended_nonabandoned"] += int(completed)
            if completed:
                exact["ended_nonabandoned_deck_and_relic_exact"] += int(both_exact)
            outcome_exact[result]["runs"] += 1
            outcome_exact[result]["both_exact"] += int(both_exact)
            if not deck_ids_exact:
                mismatch_reasons["final_deck_card_multiset_mismatch"] += 1
            elif not deck_exact:
                mismatch_reasons["final_deck_upgrade_level_mismatch"] += 1
            if not relic_exact:
                mismatch_reasons["final_relic_multiset_mismatch"] += 1
            if run_warnings:
                mismatch_reasons["runs_with_forward_reconstruction_warnings"] += 1
                for label, count in run_warnings.items():
                    mismatch_reasons[label] += count
            run_records[run_hash] = {
                "run_id": run_hash,
                "player_token": run.get("player_token") if isinstance(run.get("player_token"), str) and run.get("player_token").strip() else None,
                "start_time": run.get("start_time"),
                "run_result": result,
                "build_id": run.get("build_id"),
            }

    # Player history is built only from selected Discovery target runs.
    history_groups = defaultdict(list)
    for record in run_records.values():
        if record["player_token"]:
            history_groups[record["player_token"]].append(record)
    history_by_run = _player_history(history_groups)
    for feature in decision_features.values():
        record = run_records.get(feature.get("run_id"), {})
        token = record.get("player_token")
        history = history_by_run.get(feature.get("run_id"), {}) if token else {
            "prior_run_count": 0, "prior_win_rate": None, "player_history_band": "missing_token"
        }
        feature["context"].update(history)
        feature["context"]["player_history_source"] = "prior completed Discovery-slice runs for same token; current run excluded" if token else "token missing; separate category"

    context_quality = {
        "player_history_band_distribution": dict(sorted(Counter(row["context"].get("player_history_band", "unknown") for row in decision_features.values()).items())),
        "prestate_rows_with_parser_warnings": sum(bool(row["context"].get("prestate_has_parser_warning")) for row in decision_features.values()),
        "hp_band_distribution": dict(sorted(Counter(row["context"].get("hp_band", "unknown") for row in decision_features.values()).items())),
        "reconstructed_deck_feature_rows": sum(not row["context"].get("prestate_has_parser_warning", True) for row in decision_features.values()),
    }
    audit_report = {
        "scope": {"character": "CHARACTER.SILENT", "game_mode": "standard", "ascension": 10,
                  "build_ids": list(target_builds), "analysis_partition": "discovery_only",
                  "confirmation_read": False},
        "discovery_membership": {"seed": DEFAULT_SEED, "algorithm": "Stage 0 SHA-256(seed + NUL + token:<player_token> or run:<run_hash>) with the frozen 70% discovery cutoff",
                                 "membership_recomputed_from_raw_only_for_filtering": True},
        "discovery_inputs": {"decisions_file": str(discovery_decisions_path), "decision_rows": len(discovery_rows),
                             "distinct_run_ids_requested": len(wanted)},
        "raw_runs": {"discovery_decision_run_ids": len(wanted), "discovery_partition_games_found": len(target_ids_seen),
                     "discovery_decision_run_ids_missing_from_raw": len(wanted - target_ids_seen),
                     "target_runs_audited": exact["runs_total"],
                     "decision_nodes_matched": matching_decisions,
                     "selected_action_found_in_candidate_list": decision_selected_matches_candidate,
                     "selected_card_also_in_same_node_cards_gained": decision_selected_in_same_node_gain,
                     "same_node_gain_interpretation": "Evidence that node-level cards_gained can include the choice made at that node; excluded from pre-choice reconstruction."},
        "ending_inventory_reconciliation": {
            "method": "Start with canonical Silent A10 starter deck (5 Strikes, 5 Defends, Neutralize, Survivor, Ascender's Bane) and Ring of the Snake; replay map_point_history deltas in node order, then compare unordered multisets to players[0].deck/relics. Cards compare both ID-only and ID+upgrade.",
            "runs_total": exact["runs_total"],
            "ended_nonabandoned_runs": exact["ended_nonabandoned"],
            "deck_id_exact_runs": exact["deck_id_exact"],
            "deck_id_exact_rate": exact["deck_id_exact"] / exact["runs_total"] if exact["runs_total"] else None,
            "deck_id_and_upgrade_exact_runs": exact["deck_id_upgrade_exact"],
            "deck_id_and_upgrade_exact_rate": exact["deck_id_upgrade_exact"] / exact["runs_total"] if exact["runs_total"] else None,
            "relic_exact_runs": exact["relic_exact"],
            "relic_exact_rate": exact["relic_exact"] / exact["runs_total"] if exact["runs_total"] else None,
            "deck_and_relic_exact_runs": exact["deck_and_relic_exact"],
            "deck_and_relic_exact_rate": exact["deck_and_relic_exact"] / exact["runs_total"] if exact["runs_total"] else None,
            "ended_nonabandoned_deck_and_relic_exact_runs": exact["ended_nonabandoned_deck_and_relic_exact"],
            "ended_nonabandoned_deck_and_relic_exact_rate": exact["ended_nonabandoned_deck_and_relic_exact"] / exact["ended_nonabandoned"] if exact["ended_nonabandoned"] else None,
            "by_run_result": {k: {"runs": v["runs"], "deck_and_relic_exact": v["both_exact"], "rate": v["both_exact"] / v["runs"] if v["runs"] else None} for k, v in sorted(outcome_exact.items())},
            "floor_added_to_deck_audit": floor_one,
            "main_mismatch_and_warning_counts": dict(sorted(mismatch_reasons.items())),
        },
        "node_field_coverage": {"nodes": all_node_count, "fields": {
            name: {**values, "present_rate": values["nodes_present"] / all_node_count if all_node_count else None,
                  "nonempty_rate": values["nodes_nonempty"] / all_node_count if all_node_count else None}
            for name, values in field_stats.items()}, "nonempty_event_node_counts": dict(sorted(event_counts.items()))},
        "mechanics_feature_definitions": {
            "discard_package_count": {
                "definition": "Count cards with explicit player-action text that discards cards; exclude the universal starting Survivor so this does not make every run automatically qualify.",
                "included": sorted(DISCARD_ENABLERS),
                "excluded_checks": {"BACKFLIP": "Gain Block and draw; no discard in the retrieved description.", "REFLEX": "Draw effect; does not discard cards.", "TACTICIAN": "Energy effect; does not discard cards.", "SURVIVOR": "Explicit discard effect, but the universal starter copy is excluded; additional copies are not separately counted in this simple feature.", "CONCENTRATE": "Not present in local v0.111.0 vocab or Codex card table.", "TUMBLE": "Not present in local v0.111.0 vocab or Codex card table."},
                "other_explicit_discard_cards_not_selected_for_package": {"SECOND_WIND": "Exhausts cards, not discard.", "BURNING_PACT": "Exhausts a card, not discard.", "DISCARD_PILE_RETRIEVAL": "Cards that mention retrieving from the discard pile do not themselves discard cards."},
                "verification_source": "Spire Codex public /api/cards response checked 2026-12-06; IDs intersected with local vocab-v01110.txt. API response is not version-pinned; exact historical text should be revalidated against an authoritative v0.111.x card database before confirmatory use.",
            }
        },
        "feature_timing_and_boundaries": {
            "pre_choice_deck": "Provisional forward reconstruction from canonical starting loadout and strictly earlier map nodes; same-node changes are deliberately withheld.",
            "current_hp_max_hp": "Copied from the current map-point stats; event timing relative to combat/reward remains unverified. hp_band is a noisy/possibly post-event covariate.",
            "current_gold": "Map-point snapshot; shop/event timing not guaranteed to precede the offer.",
            "room_type": "From the decision map-point's room metadata; reward-interface boundary remains provisional.",
            "starting_loadout": "Canonical baseline may be altered by starting events/modifiers; final-inventory match is a validation check, not proof of every intermediate snapshot.",
            "state_feature_rows": len(decision_features),
            **context_quality,
        },
        "replay_probe": replay_probe or {
            "status": "No target Discovery replay journal retrieved in this run.",
            "notes": "Structured shared-run endpoint is distinct from the replay journal endpoint; no replay-derived human state was used.",
        },
        "privacy": {"player_token_values_written": False, "run_hash_values_written": False},
    }
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(audit_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Return a list, rather than keyed by decision_id, to simplify downstream screens.
    return audit_report, list(decision_features.values())


def _room_type(node):
    rooms = node.get("rooms") or []
    if len(rooms) == 1 and isinstance(rooms[0], dict) and isinstance(rooms[0].get("room_type"), str):
        return rooms[0]["room_type"].lower()
    return "unknown"


def summarize_ai_replays(replay_dir, vocab_path):
    """Describe the already-recorded 32 greedy AI replays; no simulation is run."""
    import gzip
    vocab = Path(vocab_path).read_text(encoding="utf-8").splitlines()

    def card_name(index):
        return vocab[index].removeprefix("CARD.") if isinstance(index, int) and 0 <= index < len(vocab) else None

    targets = {"ACCURACY", "HIDDEN_DAGGERS", "EXPOSE", "TACTICIAN", "REFLEX"}
    offered_rows = []
    replay_count = 0
    step_count = 0
    invalid_action_rows = 0
    import glob
    for file_path in sorted(Path(replay_dir).glob("*.jsonl.gz")):
        with gzip.open(file_path, "rt", encoding="utf-8") as stream:
            try:
                header = json.loads(next(stream))
            except (StopIteration, json.JSONDecodeError):
                continue
            replay_count += 1
            for step_index, line in enumerate(stream):
                step_count += 1
                try:
                    step = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if step.get("d") != 3:
                    continue
                candidates = []
                actions = []
                for c in step.get("c", []):
                    card_id = None
                    if isinstance(c, list) and c and c[0] == 7 and len(c) > 1 and isinstance(c[1], list) and len(c[1]) > 1 and c[1][0] == 4:
                        card_id = card_name(c[1][1])
                    if card_id:
                        actions.append("CARD." + card_id)
                        candidates.append(card_id)
                    elif isinstance(c, list) and c and c[0] == 8:
                        actions.append("ALT:SKIP")
                    else:
                        actions.append("OTHER_ACTION")
                matches = sorted(targets.intersection(candidates))
                if not matches:
                    continue
                action_index = step.get("a")
                actual = actions[action_index] if isinstance(action_index, int) and 0 <= action_index < len(actions) else "INVALID_INDEX"
                invalid_action_rows += int(actual == "INVALID_INDEX")
                game_state = step.get("g") or [None] * 5
                act = game_state[0] + 1 if isinstance(game_state[0], int) else None
                hp, max_hp = game_state[2], game_state[3]
                deck = step.get("deck") or []
                card_counts = Counter(card_name(c[0]) for c in deck if isinstance(c, list) and c)
                shiv_count = sum(card_counts[x] for x in SHIV_GENERATORS)
                discard_count = sum(card_counts[x] for x in DISCARD_ENABLERS)
                poison_count = sum(card_counts[x] for x in POISON_CARDS)
                probabilities = {idx: prob for idx, prob in step.get("pr", []) if isinstance(idx, int) and isinstance(prob, (int, float))}
                for target in matches:
                    target_indexes = [i for i, action in enumerate(actions) if action == "CARD." + target]
                    target_probability = sum(probabilities[i] for i in target_indexes if i in probabilities) if any(i in probabilities for i in target_indexes) else None
                    recorded_action_probabilities = {}
                    for action_i, probability in probabilities.items():
                        if action_i < len(actions):
                            recorded_action_probabilities[actions[action_i]] = recorded_action_probabilities.get(actions[action_i], 0.0) + probability
                    offered_rows.append({
                        "card": target,
                        "seed": header.get("seed"),
                        "act": act,
                        "floor": game_state[1] if len(game_state) > 1 else None,
                        "hp_band": _hp_band(hp, max_hp),
                        "deck_size": len(deck),
                        "shiv_generator_count": shiv_count,
                        "discard_synergy_count": discard_count,
                        "poison_card_count": poison_count,
                        "candidates": candidates,
                        "ai_action": actual,
                        "picked_target": actual == "CARD." + target,
                        "target_probability": target_probability,
                        "probabilities_recorded": bool(probabilities),
                        "target_probability_reported": target_probability is not None,
                        "recorded_action_probabilities": recorded_action_probabilities,
                        "other_action": actual if actual != "CARD." + target else None,
                        "outcome_win": header.get("win"),
                    })
    summary = {"source": str(replay_dir), "replay_files": replay_count, "decision_steps": step_count,
               "candidate_offer_rows": len(offered_rows), "targets": {}}
    for target in sorted(targets):
        rows = [row for row in offered_rows if row["card"] == target]
        distribution = Counter(row["ai_action"] for row in rows)
        by_act = {}
        for act in sorted({row["act"] for row in rows if row["act"] is not None}):
            subset = [row for row in rows if row["act"] == act]
            by_act[str(act)] = {"offers": len(subset), "target_picks": sum(r["picked_target"] for r in subset),
                                "pick_rate": sum(r["picked_target"] for r in subset) / len(subset),
                                "mean_target_probability": (sum(r["target_probability"] for r in subset if r["target_probability"] is not None) /
                                                            sum(r["target_probability"] is not None for r in subset)) if any(r["target_probability"] is not None for r in subset) else None,
                                "target_probability_reported_rows": sum(r["target_probability_reported"] for r in subset),
                                "probability_recorded_rows": sum(r["probabilities_recorded"] for r in subset),
                                "action_distribution": dict(sorted(Counter(r["ai_action"] for r in subset).items()))}
        reported_action_probabilities = defaultdict(list)
        for row in rows:
            for action_name, probability in row["recorded_action_probabilities"].items():
                reported_action_probabilities[action_name].append(probability)
        summary["targets"][target] = {
            "offers": len(rows), "target_picks": sum(row["picked_target"] for row in rows),
            "target_pick_rate": sum(row["picked_target"] for row in rows) / len(rows) if rows else None,
            "mean_target_probability": (sum(row["target_probability"] for row in rows if row["target_probability"] is not None) /
                                        sum(row["target_probability"] is not None for row in rows)) if any(row["target_probability"] is not None for row in rows) else None,
            "target_probability_reported_rows": sum(row["target_probability_reported"] for row in rows),
            "probability_recorded_rows": sum(row["probabilities_recorded"] for row in rows),
            "mean_recorded_action_probabilities_by_action": {name: {"rows_reported": len(values), "mean_probability_when_reported": sum(values) / len(values)} for name, values in sorted(reported_action_probabilities.items())},
            "actual_action_distribution": dict(sorted(distribution.items())),
            "by_act": by_act,
            "contexts": {
                "shiv_generator_count_distribution": dict(sorted(Counter(str(row["shiv_generator_count"]) for row in rows).items())),
                "deck_size_bins": dict(sorted(Counter("le_15" if row["deck_size"] <= 15 else "16_20" if row["deck_size"] <= 20 else "gt_20" for row in rows).items())),
                "hp_band_distribution": dict(sorted(Counter(row["hp_band"] for row in rows).items())),
            },
        }
    summary["selected_action_index_errors"] = invalid_action_rows
    candidate_file = Path(replay_dir).parent / "candidate-decisions.jsonl"
    if candidate_file.is_file():
        with candidate_file.open(encoding="utf-8") as candidate_handle:
            stored_rows = [json.loads(line) for line in candidate_handle if line.strip()]
        check = {"file_rows": len(stored_rows), "cards": {}}
        for target in ("ACCURACY", "HIDDEN_DAGGERS", "EXPOSE"):
            subset = [row for row in stored_rows if target in row.get("matched_rules", [])]
            check["cards"][target] = {
                "stored_candidate_rows": len(subset),
                "stored_target_picks": sum(row.get("ai_action") == "CARD." + target for row in subset),
                "replay_parser_offer_rows": summary["targets"][target]["offers"],
                "offer_count_matches": len(subset) == summary["targets"][target]["offers"],
                "stored_action_distribution": dict(sorted(Counter(row.get("ai_action") for row in subset).items())),
            }
        check["all_offer_counts_match"] = all(v["offer_count_matches"] for v in check["cards"].values())
        summary["existing_candidate_decisions_crosscheck"] = check
    else:
        summary["existing_candidate_decisions_crosscheck"] = {"status": "file_not_found"}
    return summary, offered_rows
