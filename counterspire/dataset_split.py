"""Deterministic player-grouped split for the Silent A10 human dataset.

Player tokens are read only from the raw run exports and are never copied into
split decision files or the public manifest. Runs without a token are assigned
individually using their run hash.
"""

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from .silent_player_dataset import TARGET_BUILDS, _scope_exclusion

DEFAULT_SEED = "stage0-silent-a10-70-30-v1"
DISCOVERY_CUTOFF = 70


def _iter_jsonl(path):
    path = Path(path)
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}: invalid JSON at line {line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}: expected a JSON object at line {line_number}")
            yield line_number, row


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _outcome(run):
    if run.get("win") is True and run.get("was_abandoned") is False:
        return "win"
    if run.get("win") is False and run.get("was_abandoned") is False:
        return "loss"
    if run.get("win") is False and run.get("was_abandoned") is True:
        return "abandoned"
    return "unknown"


def _group_key(run_hash, player_token):
    if player_token is not None and str(player_token).strip():
        return "token:" + str(player_token), True
    return "run:" + run_hash, False


def _assign_group(group_key, seed):
    """Return discovery/confirmation using a stable 70% SHA-256 threshold."""
    digest = hashlib.sha256((str(seed) + "\0" + group_key).encode("utf-8")).digest()
    bucket = int.from_bytes(digest, "big")
    cutoff = (DISCOVERY_CUTOFF * (1 << 256)) // 100
    return "discovery" if bucket < cutoff else "confirmation"


def _has_private_identity_key(value):
    if isinstance(value, dict):
        for key, nested in value.items():
            if str(key).lower() in {"player_token", "username"}:
                return True
            if _has_private_identity_key(nested):
                return True
    elif isinstance(value, list):
        return any(_has_private_identity_key(item) for item in value)
    return False


def split_player_dataset(raw_inputs, decision_inputs, output_dir, *, seed=DEFAULT_SEED,
                         target_builds=TARGET_BUILDS):
    """Group and split cleaned decisions using raw-run player tokens.

    Raw records are deduplicated globally by run_hash with the first record
    retained. Only the fixed Silent/solo/standard/A10/build scope is mapped.
    Unmapped cleaned decisions are omitted and explicitly counted in the
    manifest; callers should review that count before analysis.
    """
    raw_inputs = [Path(path) for path in raw_inputs]
    decision_inputs = [Path(path) for path in decision_inputs]
    output_dir = Path(output_dir)
    if not raw_inputs or not decision_inputs:
        raise ValueError("at least one raw input and one cleaned decision input are required")
    if not seed:
        raise ValueError("seed must be a nonempty string")
    for path in raw_inputs + decision_inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"output directory is not empty: {output_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("discovery", "confirmation"):
        (output_dir / name).mkdir(exist_ok=True)

    # Remember all run hashes before scope filtering, so first-occurrence
    # semantics are preserved even if a duplicate has different metadata.
    seen_run_hashes = set()
    run_metadata = {}
    raw_records_read = 0
    duplicate_run_hashes = 0
    raw_missing_run_hash = 0
    out_of_scope = Counter()

    for raw_path in raw_inputs:
        for _, run in _iter_jsonl(raw_path):
            raw_records_read += 1
            run_hash = run.get("run_hash")
            if not isinstance(run_hash, str) or not run_hash:
                raw_missing_run_hash += 1
                continue
            if run_hash in seen_run_hashes:
                duplicate_run_hashes += 1
                continue
            seen_run_hashes.add(run_hash)

            excluded = _scope_exclusion(run, set(target_builds))
            if excluded:
                out_of_scope[excluded] += 1
                continue
            group_key, has_token = _group_key(run_hash, run.get("player_token"))
            partition = _assign_group(group_key, seed)
            run_metadata[run_hash] = {
                "group_key": group_key,
                "partition": partition,
                "has_token": has_token,
                "outcome": _outcome(run),
                "build_id": run.get("build_id") or "unknown",
            }

    set_stats = {
        name: {
            "games": 0,
            "decisions": 0,
            "outcome_distribution": Counter(),
            "build_id_distribution": Counter(),
            "games_with_player_token": 0,
            "games_using_run_hash_fallback": 0,
            "groups": set(),
            "run_ids": set(),
            "tokens": set(),
        }
        for name in ("discovery", "confirmation")
    }
    for run_hash, metadata in run_metadata.items():
        stats = set_stats[metadata["partition"]]
        stats["games"] += 1
        stats["outcome_distribution"][metadata["outcome"]] += 1
        stats["build_id_distribution"][metadata["build_id"]] += 1
        stats["groups"].add(metadata["group_key"])
        stats["run_ids"].add(run_hash)
        if metadata["has_token"]:
            stats["games_with_player_token"] += 1
            stats["tokens"].add(metadata["group_key"])
        else:
            stats["games_using_run_hash_fallback"] += 1

    mapped_decisions = 0
    skipped_missing_run_id = 0
    skipped_unmapped_run_id = 0
    opened = {}
    try:
        for name in ("discovery", "confirmation"):
            opened[name] = (output_dir / name / "decisions.jsonl").open("x", encoding="utf-8")
        for decision_path in decision_inputs:
            for _, row in _iter_jsonl(decision_path):
                run_id = row.get("run_id")
                if not isinstance(run_id, str) or not run_id:
                    skipped_missing_run_id += 1
                    continue
                metadata = run_metadata.get(run_id)
                if metadata is None:
                    skipped_unmapped_run_id += 1
                    continue
                if _has_private_identity_key(row):
                    raise ValueError(f"{decision_path}: cleaned decision contains player_token or username")
                stats = set_stats[metadata["partition"]]
                stats["decisions"] += 1
                mapped_decisions += 1
                opened[metadata["partition"]].write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
    finally:
        for handle in opened.values():
            handle.close()

    token_overlap = len(set_stats["discovery"]["tokens"] & set_stats["confirmation"]["tokens"])
    run_id_overlap = len(set_stats["discovery"]["run_ids"] & set_stats["confirmation"]["run_ids"])
    leakage_passed = token_overlap == 0 and run_id_overlap == 0

    def finalize_stats(stats):
        return {
            "games": stats["games"],
            "decisions": stats["decisions"],
            "outcome_distribution": dict(sorted(stats["outcome_distribution"].items())),
            "build_id_distribution": dict(sorted(stats["build_id_distribution"].items())),
            "games_with_player_token": stats["games_with_player_token"],
            "games_using_run_hash_fallback": stats["games_using_run_hash_fallback"],
            "group_count": len(stats["groups"]),
        }

    manifest = {
        "schema_version": 1,
        "scope": {
            "character": "CHARACTER.SILENT",
            "players_per_run": 1,
            "game_mode": "standard",
            "ascension": 10,
            "build_ids": list(target_builds),
            "builds_combined_for_analysis_but_original_build_id_retained": True,
        },
        "split": {
            "seed": str(seed),
            "discovery_target_fraction": 0.70,
            "confirmation_target_fraction": 0.30,
            "assignment": "SHA-256(seed + NUL + group_key), unsigned digest compared with the 70% threshold",
            "group_key_rule": "nonempty player_token -> token:<player_token>; otherwise run_hash -> run:<run_hash>",
            "deduplication": "first raw record per run_hash across all raw inputs is retained",
        },
        "inputs": {
            "raw": [{"path": str(path), "sha256": _sha256(path)} for path in raw_inputs],
            "cleaned_decisions": [{"path": str(path), "sha256": _sha256(path)} for path in decision_inputs],
        },
        "raw_mapping": {
            "records_read": raw_records_read,
            "duplicate_run_hash_records_excluded": duplicate_run_hashes,
            "records_without_run_hash": raw_missing_run_hash,
            "target_games_mapped": len(run_metadata),
            "out_of_scope_unique_runs": sum(out_of_scope.values()),
            "out_of_scope_reasons": dict(sorted(out_of_scope.items())),
            "target_games_with_player_token": sum(v["has_token"] for v in run_metadata.values()),
            "target_games_using_run_hash_fallback": sum(not v["has_token"] for v in run_metadata.values()),
        },
        "sets": {name: finalize_stats(set_stats[name]) for name in ("discovery", "confirmation")},
        "cleaned_decisions": {
            "mapped_and_written": mapped_decisions,
            "skipped_missing_run_id": skipped_missing_run_id,
            "skipped_unmapped_run_id": skipped_unmapped_run_id,
            "contains_player_token_or_username": False,
        },
        "leakage_checks": {
            "token_overlap": token_overlap,
            "run_id_overlap": run_id_overlap,
            "passed": leakage_passed,
        },
    }
    if not leakage_passed:
        raise AssertionError("player/run leakage detected across dataset partitions")

    manifest_path = output_dir / "split-manifest.json"
    with manifest_path.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return manifest
