"""Paired Rust evaluation on a prespecified game panel of fixed checkpoints."""

import math

import numpy as np

from counterspire.stage2 import _holm


def _mcnemar(a, b):
    """Two-sided exact conditional binomial test with p=1/2."""
    n = a + b
    mass = term = 1
    for k in range(1, min(a, b) + 1):
        term = term * (n - k + 1) // k
        mass += term
    return min(1.0, (2 * mass) / (1 << n))


def _paired(delta, seed):
    """10k percentile resamples of whole games. Avoid false certainty on constant data."""
    values, counts = np.unique(delta, return_counts=True)
    n = len(delta)
    if len(values) == 1:
        return None
    # Resampling the histogram of paired differences is equivalent to resampling
    # indices for the mean, even on panels much larger than available memory.
    rng = np.random.default_rng(seed)
    sums = rng.multinomial(n, counts / n, size=10_000) @ values
    return (np.percentile(sums, [2.5, 97.5]) / n).tolist()


def _check(seed, outcome):
    if not isinstance(outcome, dict):
        raise TypeError("expected arm outcome")
    if "seed" in outcome and str(outcome["seed"]) != str(seed):
        raise ValueError("inconsistent game seed")
    if type(outcome.get("win")) is not bool:
        raise ValueError("win must be boolean")
    floor = outcome.get("game_floor")
    if type(floor) is not int or not 0 <= floor < 2**31:
        raise ValueError("invalid game_floor")
    if (
        outcome.get("cap_timeout", False) is not False
        or outcome.get("capped", False) is not False
        or outcome.get("done", True) is not True
    ):
        raise ValueError("expected a natural terminal in every arm")


def summarize(rows, primary, controls):
    """Compare primary minus each control. All rates/differences are fractions.

    The caller must verify panel completion against the frozen seed manifest.
    Include every comparison arm in controls. No row is removed or imputed.
    """
    if isinstance(controls, str):
        raise TypeError("controls must be a list of arm names")
    names = [primary, *controls]
    if len(names) < 2 or not all(isinstance(k, str) and k for k in names):
        raise ValueError("need a primary and at least one named control")
    if len(set(names)) != len(names):
        raise ValueError("repeated arm name")
    panel = {}
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("invalid evaluation record")
        seed = row.get("seed")
        if type(seed) is not int or not 0 <= seed < 34**12 or seed in panel:
            raise ValueError("invalid or duplicate game seed")
        arms = row.get("arms")
        if not isinstance(arms, dict) or set(arms) != set(names):
            raise ValueError("all rows must include the same prespecified arms")
        for outcome in arms.values():
            _check(seed, outcome)
        panel[seed] = arms
    n = len(panel)
    if n < 2:
        raise ValueError("need at least two game seeds")

    metrics, wins, floors = {}, {}, {}
    for arm in names:
        outcomes = [panel[s][arm] for s in sorted(panel)]
        wins[arm] = np.array([int(o["win"]) for o in outcomes], dtype=np.int64)
        floors[arm] = np.array([o["game_floor"] for o in outcomes], dtype=np.int64)
        metrics[arm] = {
            "wins": int(wins[arm].sum()),
            "runs": n,
            "win_rate": float(wins[arm].mean()),
            "mean_floor": float(floors[arm].mean()),
        }
    paired = {}
    for control in names[1:]:
        dw = wins[primary] - wins[control]
        df = floors[primary] - floors[control]
        a, b = int((dw > 0).sum()), int((dw < 0).sum())
        contrast = {
            "primary_only_wins": a,
            "control_only_wins": b,
            "discordant_pairs": a + b,
            "win_rate_difference": (a - b) / n,
            "win_rate_difference_ci_95_percentile": _paired(dw, 42),
            "mean_floor_difference": float(df.mean()),
            "mean_floor_difference_ci_95_percentile": _paired(df, 43),
            "mcnemar_exact_two_sided_p": _mcnemar(a, b),
        }
        if a + b == 0:
            # P(discordance) bounds |E[win difference]|. Invert P(0 | n, p).
            contrast["absolute_win_difference_upper_95"] = -math.expm1(
                math.log(0.05) / n
            )
        paired[control] = contrast
    adjusted = _holm({k: v["mcnemar_exact_two_sided_p"] for k, v in paired.items()})
    for k, p in adjusted.items():
        paired[k]["holm_adjusted_p"] = p
    return {
        "primary": primary,
        "pairs": n,
        "arms": metrics,
        "paired": paired,
        "inference": {
            "contrast": "primary minus named control, win differences in fractions",
            "family": "Holm over two-sided exact McNemar tests of primary vs each control",
            "intervals": "Pointwise 95% paired percentile bootstrap, 10000 draws, seeds 42/43. "
            "Null for constant differences. With zero discordance report a one-sided exact "
            "upper bound on absolute win difference. Small samples are exploratory.",
            "scope": "Fixed checkpoints and independent game seeds. Does not account for "
            "training variation, repeated evaluation or model selection.",
        },
    }
