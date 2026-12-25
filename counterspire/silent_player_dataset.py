"""Build an auditable Silent A10 card-reward dataset from Spire Codex JSONL.

The run export stores map-point summaries, not event-timestamped snapshots.
Observed HP is therefore retained separately from pre-choice state and marked
unverified. The final deck/relic inventory is never copied into a decision row.
"""

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path


TARGET_BUILDS = ("v0.111.0", "v0.111.1")
REWARD_ROOM_TYPES = {"monster", "elite", "boss"}


def iter_runs(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                run = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}: invalid JSON at line {line_number}") from exc
            if not isinstance(run, dict):
                raise ValueError(f"{path}: expected a JSON object at line {line_number}")
            yield line_number, run


def _run_result(run):
    win = run.get("win")
    abandoned = run.get("was_abandoned")
    if win is True and abandoned is False:
        return "win"
    if win is False and abandoned is False:
        return "loss"
    if win is False and abandoned is True:
        return "abandoned"
    return "unknown"


def _scope_exclusion(run, target_builds):
    players = run.get("players")
    if not isinstance(players, list) or len(players) != 1:
        return "not_exactly_one_player"
    if not isinstance(players[0], dict) or players[0].get("character") != "CHARACTER.SILENT":
        return "not_silent"
    if run.get("ascension") != 10:
        return "not_a10"
    if run.get("game_mode") != "standard":
        return "not_standard"
    if run.get("build_id") not in target_builds:
        return "build_not_in_scope"
    return None


def _card_id(choice):
    card = choice.get("card") if isinstance(choice, dict) else None
    value = card.get("id") if isinstance(card, dict) else None
    if not isinstance(value, str) or not value:
        return None
    return value.removeprefix("CARD.")


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _room_type(map_point):
    rooms = map_point.get("rooms") or []
    if len(rooms) != 1 or not isinstance(rooms[0], dict):
        return None
    room_type = rooms[0].get("room_type")
    return room_type.lower() if isinstance(room_type, str) else None


def _extract_screens(run, source, source_line, report):
    run_hash = run.get("run_hash")
    if not isinstance(run_hash, str) or not run_hash:
        run_hash = None
    result = _run_result(run)
    records = []
    ambiguous_records = []

    for act, history in enumerate(run.get("map_point_history") or [], 1):
        if not isinstance(history, list):
            continue
        for map_point_index, map_point in enumerate(history, 1):
            if not isinstance(map_point, dict):
                continue
            stats_rows = map_point.get("player_stats") or []
            if len(stats_rows) != 1 or not isinstance(stats_rows[0], dict):
                if any(isinstance(s, dict) and s.get("card_choices") for s in stats_rows):
                    report["ambiguous_boundary_records"] += 1
                    report["ambiguous_reasons"].update(["player_stats_row_count_not_one"])
                    ambiguous_records.append({
                        "run_id": run_hash,
                        "source": source,
                        "source_line": source_line,
                        "act": act,
                        "map_point_index_in_act": map_point_index,
                        "map_point_type": map_point.get("map_point_type"),
                        "quality_flags": ["player_stats_row_count_not_one"],
                    })
                continue
            stats = stats_rows[0]
            choices = stats.get("card_choices")
            if not isinstance(choices, list) or not choices:
                continue

            room_type = _room_type(map_point)
            if room_type is None:
                report["ambiguous_boundary_records"] += 1
                report["ambiguous_reasons"].update(["room_type_missing_or_multiple_rooms"])
                ambiguous_records.append({
                    "run_id": run_hash,
                    "source": source,
                    "source_line": source_line,
                    "act": act,
                    "map_point_index_in_act": map_point_index,
                    "map_point_type": map_point.get("map_point_type"),
                    "candidate_count": len(choices),
                    "quality_flags": ["room_type_missing_or_multiple_rooms"],
                })
                continue
            if room_type not in REWARD_ROOM_TYPES:
                report["noncombat_card_choice_records_excluded"] += 1
                continue

            report["combat_card_choice_records_seen"] += 1
            card_ids = [_card_id(choice) for choice in choices]
            picked_flags = [choice.get("was_picked") for choice in choices if isinstance(choice, dict)]
            picked_ids = [
                _card_id(choice)
                for choice in choices
                if isinstance(choice, dict) and choice.get("was_picked") is True
            ]
            issues = []
            if len(card_ids) != 3:
                issues.append("candidate_count_not_three")
            if any(card_id is None for card_id in card_ids):
                issues.append("candidate_id_missing")
            if None not in card_ids and len(set(card_ids)) != len(card_ids):
                issues.append("duplicate_candidate_ids")
            if len(picked_flags) != len(choices) or any(type(flag) is not bool for flag in picked_flags):
                issues.append("picked_flag_missing_or_invalid")
            if len(picked_ids) > 1:
                issues.append("multiple_picks")

            if issues:
                report["ambiguous_boundary_records"] += 1
                report["ambiguous_reasons"].update(issues)
                ambiguous_records.append({
                    "run_id": run_hash,
                    "source": source,
                    "source_line": source_line,
                    "act": act,
                    "map_point_index_in_act": map_point_index,
                    "room_type": room_type,
                    "candidate_count": len(choices),
                    "picked_count": len(picked_ids),
                    "quality_flags": issues,
                })
                continue

            report["clean_screen_count"] += 1
            hp = stats.get("current_hp")
            max_hp = stats.get("max_hp")
            has_hp = isinstance(hp, (int, float)) and not isinstance(hp, bool)
            has_max_hp = isinstance(max_hp, (int, float)) and not isinstance(max_hp, bool)
            report["observed_current_hp_count"] += int(has_hp)
            report["observed_max_hp_count"] += int(has_max_hp)
            action = picked_ids[0] if picked_ids else "SKIP"
            report["clean_pick_count"] += int(bool(picked_ids))
            report["skip_inferred_count"] += int(not picked_ids)
            records.append({
                "decision_id": f"{run_hash or 'missing-run-hash'}:line-{source_line}:{act}:{map_point_index}",
                "run_id": run_hash,
                "seed": run.get("seed"),
                "build_id": run.get("build_id"),
                "character": "SILENT",
                "ascension": 10,
                "game_mode": "standard",
                "act": act,
                "map_point_index_in_act": map_point_index,
                "floor_index_quality": "history_order_proxy_not_validated_as_floor",
                "map_point_type": map_point.get("map_point_type"),
                "room_type": room_type,
                "reward_interface_boundary_status": "inferred_from_single_combat_room; not_independently_verified",
                "candidate_cards": card_ids,
                "action": action,
                "action_quality": "picked_flag_observed" if picked_ids else "skip_inferred_from_all_candidates_unpicked",
                "run_result": result,
                "run_win": run.get("win") if type(run.get("win")) is bool else None,
                "state": {
                    "current_hp_observed": hp if has_hp else None,
                    "max_hp_observed": max_hp if has_max_hp else None,
                    "hp_pre_choice_status": "timing_unverified",
                    "pre_choice_deck": None,
                    "pre_choice_deck_status": "not_present_as_time-stamped_snapshot",
                    "pre_choice_relics": None,
                    "pre_choice_relics_status": "not_present_as_time-stamped_snapshot",
                },
                "quality_flags": [
                    "card_choices_observed_on_map_point_with_single_combat_room",
                    "reward_interface_boundary_not_independently_verified",
                    "pre_choice_state_not_verified",
                ],
                "source": {"file": source, "line": source_line, "map_point_index_in_act": map_point_index},
            })
    return records, ambiguous_records


def build_silent_player_dataset(input_path, output_dir, *, target_builds=TARGET_BUILDS):
    """Stream a raw Spire Codex JSONL(.gz) into cleaned rows and an audit report."""

    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    decision_path = output_dir / "decisions.jsonl"
    ambiguous_path = output_dir / "ambiguous.jsonl"

    total_records = 0
    unique_records = 0
    duplicates = 0
    duplicate_conflicts = 0
    missing_run_hash = 0
    seen_run_hashes = {}
    run_counts_by_build = Counter()
    target_runs_by_build = Counter()
    target_outcomes_by_build = Counter()
    exclusion_counts = Counter()
    report_detail = {
        "combat_card_choice_records_seen": 0,
        "noncombat_card_choice_records_excluded": 0,
        "ambiguous_boundary_records": 0,
        "ambiguous_reasons": Counter(),
        "clean_screen_count": 0,
        "clean_pick_count": 0,
        "skip_inferred_count": 0,
        "observed_current_hp_count": 0,
        "observed_max_hp_count": 0,
    }

    with decision_path.open("w", encoding="utf-8") as decisions, ambiguous_path.open("w", encoding="utf-8") as ambiguous:
        for source_line, run in iter_runs(input_path):
            total_records += 1
            run_hash = run.get("run_hash")
            if isinstance(run_hash, str) and run_hash:
                digest = hashlib.sha256(json.dumps(run, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).digest()
                if run_hash in seen_run_hashes:
                    duplicates += 1
                    if seen_run_hashes[run_hash] != digest:
                        duplicate_conflicts += 1
                    continue
                seen_run_hashes[run_hash] = digest
            else:
                missing_run_hash += 1
            unique_records += 1
            build = run.get("build_id")
            if isinstance(build, str):
                run_counts_by_build[build] += 1
            excluded = _scope_exclusion(run, set(target_builds))
            if excluded:
                exclusion_counts[excluded] += 1
                continue
            target_runs_by_build[build] += 1
            result = _run_result(run)
            target_outcomes_by_build[f"{build}:{result}"] += 1
            rows, ambiguous_rows = _extract_screens(run, str(input_path), source_line, report_detail)
            for row in rows:
                decisions.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            for row in ambiguous_rows:
                ambiguous.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    decision_bytes = decision_path.stat().st_size
    ambiguous_bytes = ambiguous_path.stat().st_size
    clean_count = report_detail["clean_screen_count"]
    result = {
        "scope": {
            "character": "SILENT",
            "ascension": 10,
            "game_mode": "standard",
            "build_ids": list(target_builds),
            "decision_definition": "ordinary combat/elite/boss reward; exactly 3 distinct card IDs; 0 or 1 observed pick",
            "reward_boundary_validation": "provisional map-point room metadata only; no target-version replay audit has verified the interface transition",
        },
        "source": {
            "file": str(input_path),
            "raw_bytes": input_path.stat().st_size,
            "sha256": _sha256(input_path),
            "records_read": total_records,
            "unique_records_after_run_hash_dedup": unique_records,
            "duplicate_run_hash_records_excluded": duplicates,
            "duplicate_run_hash_conflicting_content": duplicate_conflicts,
            "records_without_run_hash_not_deduplicated": missing_run_hash,
            "note": "Counts describe this input snapshot; records without run_hash are not deduplicated; conflicting duplicates retain the first record.",
        },
        "runs_by_build_in_input": dict(sorted(run_counts_by_build.items())),
        "target_runs_by_build": dict(sorted(target_runs_by_build.items())),
        "target_run_outcomes_by_build": dict(sorted(target_outcomes_by_build.items())),
        "out_of_scope_reasons": dict(sorted(exclusion_counts.items())),
        "decisions": {
            "combat_card_choice_records_seen": report_detail["combat_card_choice_records_seen"],
            "provisional_screen_records_emitted": clean_count,
            "ambiguous_boundary_records": report_detail["ambiguous_boundary_records"],
            "noncombat_card_choice_records_excluded": report_detail["noncombat_card_choice_records_excluded"],
            "candidate_card_list_complete_count": clean_count,
            "candidate_card_list_complete_rate_of_combat_records": clean_count / report_detail["combat_card_choice_records_seen"] if report_detail["combat_card_choice_records_seen"] else None,
            "action_record_complete_count": clean_count,
            "action_record_complete_rate_of_combat_records": clean_count / report_detail["combat_card_choice_records_seen"] if report_detail["combat_card_choice_records_seen"] else None,
            "observed_picked_card_count": report_detail["clean_pick_count"],
            "skip_inferred_from_no_picked_flags_count": report_detail["skip_inferred_count"],
            "observed_current_hp_count": report_detail["observed_current_hp_count"],
            "observed_max_hp_count": report_detail["observed_max_hp_count"],
            "pre_choice_hp_reliably_timed_count": 0,
            "pre_choice_deck_reliably_reconstructed_count": 0,
            "pre_choice_relics_reliably_reconstructed_count": 0,
            "ambiguous_reasons": dict(sorted(report_detail["ambiguous_reasons"].items())),
            "state_limitations": [
                "combat room type is inferred from a single rooms entry; card reward interface transition is not independently replay-verified",
                "current_hp/max_hp are copied as map-point observations but their timing relative to card selection is unverified",
                "the run-level player deck/relics are end-of-run inventories, not pre-choice snapshots, and are not substituted",
                "map-point history order is preserved; map-point index is not asserted to be the game floor number",
                "zero picked flags are represented as an inferred skip, not an independently verified explicit skip action",
            ],
        },
        "cleaned_output": {
            "decisions_file": decision_path.name,
            "decisions_bytes": decision_bytes,
            "ambiguous_file": ambiguous_path.name,
            "ambiguous_bytes": ambiguous_bytes,
            "total_filtered_bytes": decision_bytes + ambiguous_bytes,
            "contains_player_token_or_username": False,
            "traceability": "run_hash + source JSONL line + act/map-point index; records without run_hash retain source line provenance",
        },
    }
    report_path = output_dir / "quality-report.json"
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result
