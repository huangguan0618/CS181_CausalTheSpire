"""Compare two policies on the same set of independently seeded runs."""

import gzip
import json
import math
import random


def _read_runs(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    rows = {}
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            seed = row.get("seed")
            if not isinstance(seed, str) or not seed:
                raise ValueError(f"{path}:{line_number}: run needs a nonempty seed")
            if seed in rows:
                raise ValueError(f"{path}: duplicate seed {seed!r}")
            if "win" not in row or "floor" not in row:
                raise ValueError(f"{path}:{line_number}: run needs win and floor")
            win = row["win"]
            if isinstance(win, bool):
                win = int(win)
            elif win in (0, 1, "0", "1"):
                win = int(win)
            else:
                raise ValueError(f"{path}:{line_number}: win must be boolean or 0/1")
            try:
                floor = float(row["floor"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: floor must be numeric") from exc
            rows[seed] = {"win": win, "floor": floor}
    return rows


def _bootstrap_ci(differences, samples, seed):
    rng = random.Random(seed)
    n = len(differences)
    values = sorted(
        sum(rng.choice(differences) for _ in range(n)) / n
        for _ in range(samples)
    )
    return [values[math.floor(0.025 * (samples - 1))],
            values[math.ceil(0.975 * (samples - 1))]]


def compare_run_outcomes(baseline_path, intervention_path,
                         bootstrap_samples=10000, seed=0):
    """Return paired win/floor differences, bootstrap CIs, and exact McNemar p.

    Each seed must appear exactly once in both files. The intervention-minus-
    baseline win and floor differences are resampled by seed, keeping each pair
    intact. This estimates only the effects of the specified policy change.
    """

    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    baseline = _read_runs(baseline_path)
    intervention = _read_runs(intervention_path)
    if len(baseline) < 2:
        raise ValueError("need at least two paired seeds")
    if baseline.keys() != intervention.keys():
        missing_intervention = sorted(baseline.keys() - intervention.keys())[:5]
        missing_baseline = sorted(intervention.keys() - baseline.keys())[:5]
        raise ValueError(
            "seed sets must match; "
            f"missing intervention={missing_intervention}, missing baseline={missing_baseline}"
        )

    pairs = [(baseline[key], intervention[key]) for key in sorted(baseline)]
    win_diffs = [after["win"] - before["win"] for before, after in pairs]
    floor_diffs = [after["floor"] - before["floor"] for before, after in pairs]
    baseline_wins = sum(before["win"] for before, _ in pairs)
    intervention_wins = sum(after["win"] for _, after in pairs)
    baseline_only = sum(before["win"] == 1 and after["win"] == 0 for before, after in pairs)
    intervention_only = sum(before["win"] == 0 and after["win"] == 1 for before, after in pairs)
    discordant = baseline_only + intervention_only
    if discordant:
        tail = sum(math.comb(discordant, k) for k in range(min(baseline_only, intervention_only) + 1))
        mcnemar_p = min(1.0, 2 * tail / (2 ** discordant))
    else:
        mcnemar_p = 1.0
    n = len(pairs)
    return {
        "method": "paired_seed_policy_intervention",
        "estimand": "intervention policy minus baseline policy",
        "pairs": n,
        "baseline_win_rate": baseline_wins / n,
        "intervention_win_rate": intervention_wins / n,
        "win_rate_difference": sum(win_diffs) / n,
        "win_rate_difference_ci_95_percentile": _bootstrap_ci(win_diffs, bootstrap_samples, seed),
        "baseline_only_wins": baseline_only,
        "intervention_only_wins": intervention_only,
        "paired_discordant_win_pairs": discordant,
        "mcnemar_exact_two_sided_p": mcnemar_p,
        "baseline_mean_floor": sum(before["floor"] for before, _ in pairs) / n,
        "intervention_mean_floor": sum(after["floor"] for _, after in pairs) / n,
        "mean_floor_difference": sum(floor_diffs) / n,
        "mean_floor_difference_ci_95_percentile": _bootstrap_ci(floor_diffs, bootstrap_samples, seed + 1),
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": seed,
    }
