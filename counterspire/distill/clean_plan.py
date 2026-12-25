"""Registered clean-kd-v1 panels, RNG substreams and prospective power calculation."""

import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist

from .runtime import GAME_SEED_LIMIT

ROOT = Path(__file__).resolve().parents[2]
PLAN_PATH = ROOT / "configs/clean-kd-v1.panels.json"
PROTOCOL = "clean-kd-v1"
STARTS = (7101, 7102, 7103)
QA_SEEDS = tuple(range(900000000001, 900000000017))
HISTORICAL_EXCLUSION = (0, 1_000_000_000)
PANEL_FIRST = {"W": 900000001001, "G": 900000002001, "C": 900000003001,
               "Vdev": 900000004001, "E": 900000010001}
BASE_COUNTS = {"W": 200, "G": 600, "C": 240, "Vdev": 256}
E_RESERVE_END = 900000020000
SOURCE = ROOT / "results/cf-r2-20261219/summary.json"


def derive_seed(start, purpose, ordinal=0):
    if type(start) is not int or start not in (0, *STARTS):
        raise ValueError("unknown start ID")
    if not isinstance(purpose, str) or not purpose or "|" in purpose:
        raise ValueError("invalid RNG purpose")
    if type(ordinal) is not int or ordinal < 0:
        raise ValueError("ordinal must be a nonnegative integer")
    raw = f"{PROTOCOL}|{start}|{purpose}|{ordinal}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], "big")


def wilson_upper(discordant, n, alpha=0.05):
    if not 0 <= discordant <= n or n <= 0 or not 0 < alpha < 1:
        raise ValueError("invalid historical paired count")
    p = discordant / n
    z = NormalDist().inv_cdf(1 - alpha / 2)
    return (p + z*z/(2*n) + z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))) / (1 + z*z/n)


def power_bound(n, gain, variance, *, rho=1.0, alpha=0.05):
    """Normal approximation with a union bound for the three positivity gates.

    All three starts have the same assumed true gain and marginal variance
    bound. Perfect correlation is conservative for the average estimator.
    """
    if n <= 0 or not 0 < gain <= 1 or not 0 < variance <= 1 or not 0 <= rho <= 1:
        raise ValueError("invalid power assumptions")
    z = NormalDist().inv_cdf(1 - alpha/2)
    marginal_z = gain * math.sqrt(n / variance)
    aggregate_z = marginal_z * math.sqrt(3 / (1 + 2*rho))
    positive_ci = NormalDist().cdf(aggregate_z - z)
    wrong_sign = NormalDist().cdf(-marginal_z)
    # The standard library NormalDist CDF varies by a few floating-point ULPs
    # across Python releases. Freeze probabilities at ample planning precision.
    return {"positive_ci_power": round(positive_ci, 12),
            "per_start_nonpositive": round(wrong_sign, 12),
            "joint_gate_lower_bound": round(max(0.0, positive_ci - 3*wrong_sign), 12)}


def required_games(gain, variance, target=0.8, *, rho=1.0, alpha=0.05):
    if not 0 < target < 1:
        raise ValueError("invalid target power")
    low, high = 0, 1
    while power_bound(high, gain, variance, rho=rho, alpha=alpha)["joint_gate_lower_bound"] < target:
        high *= 2
    while high - low > 1:
        mid = (high + low)//2
        if power_bound(mid, gain, variance, rho=rho, alpha=alpha)["joint_gate_lower_bound"] >= target:
            high = mid
        else:
            low = mid
    return high


def power_plan():
    historic = json.loads(SOURCE.read_text())["paired"]["cf_vs_uniform"]
    n, discordant = historic["pairs"], historic["paired_discordant_win_pairs"]
    if (n, discordant) != (300, 88):
        raise ValueError("historical variance proxy differs from registered evidence")
    gain, target, alpha = 0.03, 0.8, 0.05
    variance = wilson_upper(discordant, n, alpha)
    minimum = required_games(gain, variance, target, alpha=alpha)
    count = math.ceil(minimum / 100) * 100
    sensitivity = [
        {"variance": q, "rho": rho,
         "required_games": required_games(gain, q, target, rho=rho, alpha=alpha),
         **power_bound(count, gain, q, rho=rho, alpha=alpha)}
        for q in (discordant/n, variance, 1.0) for rho in (0.0, 0.5, 1.0)]
    return {"source": str(SOURCE.relative_to(ROOT)),
            "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            "proxy_pairs": n, "proxy_discordant": discordant,
            "minimum_useful_gain_pp": 100*gain, "target_power": target, "alpha": alpha,
            "variance_upper": variance, "rho": 1.0, "minimum_games": minimum,
            "confirmation_games": count, **power_bound(count, gain, variance, alpha=alpha),
            "sensitivity": sensitivity,
            "assumptions": ["Equal positive 3 pp true effects at each fixed start",
                            "Variance of paired difference <= upper Wilson discordance rate",
                            "Worst correlation rho=1 for variance of mean across starts",
                            "Normal approximation, 95% two-sided lower confidence bound",
                            "Union bound subtracts each start's nonpositive probability"]}


def _rng(panels):
    return {
        str(start): {
            "batch-W": [derive_seed(start, "batch-W", epoch) for epoch in range(6)],
            "batch-G": [derive_seed(start, "batch-G", epoch) for epoch in range(3)],
            "pair-G": [derive_seed(start, "pair-G", index) for index, _ in enumerate(panels["G"])],
            "pair-C": [derive_seed(start, "pair-C", index) for index, _ in enumerate(panels["C"])],
            "fold-G": derive_seed(start, "fold-G"),
            "permute-G": derive_seed(start, "permute-G"),
            "mechanism-bootstrap": derive_seed(start, "mechanism-bootstrap"),
        } for start in STARTS}


def make_plan():
    power = power_plan()
    counts = {**BASE_COUNTS, "E": power["confirmation_games"]}
    panels = {name: list(range(PANEL_FIRST[name], PANEL_FIRST[name]+count))
              for name, count in counts.items()}
    return {"protocol": PROTOCOL, "starts": list(STARTS), "panels": panels,
            "qa_seeds": list(QA_SEEDS), "historical_exclusion": list(HISTORICAL_EXCLUSION),
            "E_reserved_end": E_RESERVE_END, "rng": _rng(panels),
            "statistics_rng": {"bootstrap": derive_seed(0, "bootstrap"),
                               "sign-flip": derive_seed(0, "sign-flip")},
            "power": power}


def panel_manifest_digest(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def validate_plan(plan):
    if plan != make_plan():
        raise ValueError("panel or RNG ledger differs from frozen clean-kd-v1 design")
    seeds = [seed for panel in plan["panels"].values() for seed in panel] + plan["qa_seeds"]
    if (len(seeds) != len(set(seeds)) or any(type(seed) is not int or not 0 <= seed < GAME_SEED_LIMIT
                                            for seed in seeds)):
        raise ValueError("overlapping or illegal game seeds")
    if any(HISTORICAL_EXCLUSION[0] <= seed <= HISTORICAL_EXCLUSION[1] for seed in seeds):
        raise ValueError("overlap with reserved historical interval")
    if max(plan["panels"]["E"]) > E_RESERVE_END:
        raise ValueError("confirmation panel exceeds reservation")
    return plan


def load_plan(path=None):
    return validate_plan(json.loads(Path(path or PLAN_PATH).read_text()))
