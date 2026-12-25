"""Grouped, fold-local public endpoint calibration and independent C diagnostics."""

import random

import numpy as np
import torch


def _feature(endpoint):
    if (endpoint["reason"] != "horizon" or len(endpoint["x"]) != 16
            or not 0 <= endpoint["kind"] < 32):
        raise ValueError("expected live public endpoint")
    x = np.concatenate((np.asarray(endpoint["x"], dtype=np.float64), np.eye(32)[endpoint["kind"]]))
    if not np.isfinite(x).all():
        raise ValueError("nonfinite public endpoint features")
    return x


def _sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


def _fit(rows, training_games):
    """NLL sum plus L2=10 on coefficients; unpenalized intercept."""
    if not rows or len({row[2] for row in rows}) != 2:
        raise ValueError("endpoint calibrator training requires both natural outcome classes")
    x = np.stack([_feature(row[1]) for row in rows])
    y = np.asarray([row[2] for row in rows], dtype=np.float64)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    design = np.column_stack((np.ones(len(x)), (x - mean) / scale))
    penalty = np.diag([0] + [10] * x.shape[1])
    coef = np.zeros(design.shape[1])
    coef[0] = np.log(y.mean() / (1 - y.mean()))

    def loss(w):
        z = design @ w
        return np.sum(np.logaddexp(0, z) - y*z) + 0.5 * w @ penalty @ w

    for _ in range(100):
        p = _sigmoid(design @ coef)
        gradient = design.T @ (p-y) + penalty @ coef
        if np.max(np.abs(gradient)) <= 1e-7:
            break
        hessian = design.T @ ((p * (1-p))[:, None] * design) + penalty
        step = np.linalg.solve(hessian, gradient)
        old = loss(coef)
        while loss(coef - step) > old and np.max(np.abs(step)) > 1e-12:
            step *= 0.5
        coef -= step
    else:
        raise RuntimeError("ridge-logistic calibration failed to converge")
    return {"mean": mean.tolist(), "scale": scale.tolist(), "coef": coef.tolist(),
            "constant": float(y.mean()), "train_games": list(training_games),
            "sample_games": sorted({row[0] for row in rows}, key=int), "samples": len(rows)}


def _predict(model, endpoint):
    if endpoint["reason"] == "win":
        return 1.0
    if endpoint["reason"] == "death":
        return 0.0
    if endpoint["reason"] == "cap":
        return None
    x = (_feature(endpoint) - np.asarray(model["mean"])) / np.asarray(model["scale"])
    p = float(_sigmoid(model["coef"][0] + x @ np.asarray(model["coef"][1:])))
    if not 0 <= p <= 1:
        raise ValueError("invalid calibrated endpoint probability")
    return p


def _panel(shards, panel):
    if not shards or shards[0]["identity"]["protocol"] != "clean-kd-v1":
        raise ValueError("empty or incompatible endpoint panel")
    identity = shards[0]["identity"]
    if identity["panel"] != panel or any(s["identity"] != identity for s in shards):
        raise ValueError("mixed or wrong collection identities in endpoint panel")
    keys = [s["run"]["seed"] for s in shards]
    if len(set(keys)) != len(keys) or any(not s.get("sha256") for s in shards):
        raise ValueError("endpoint panel requires unique games with committed shard digests")
    return identity, dict(zip(keys, shards, strict=True))


def _natural_rows(panel):
    rows = []
    for seed, shard in panel.items():
        run = shard["run"]
        if run["capped"]:
            continue
        for pair in shard["pairs"]:
            ep = pair["student"]["endpoint"]
            if ep["reason"] == "horizon":
                rows.append((seed, ep, run["win"]))
    return rows


def _seed(seed):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("expected registered uint32 RNG seed")


def build_labels(shards, *, fold_seed, permutation_seed):
    """Assign all G games to 5 folds before filtering natural live endpoints.

    Return row-aligned raw and permuted labels. NaN represents missing pairs;
    genuine zero remains finite and the fixed sign permutation moves only
    nonzero finite entries.
    """
    _seed(fold_seed)
    _seed(permutation_seed)
    identity, by_game = _panel(shards, "G")
    games = sorted(by_game, key=int)
    if len(games) < 5:
        raise ValueError("OOF calibration requires at least five registered G games")
    shuffled = list(games)
    random.Random(fold_seed).shuffle(shuffled)
    folds = {game: i % 5 for i, game in enumerate(shuffled)}
    examples = _natural_rows(by_game)
    models = []
    for fold in range(5):
        train_games = [game for game in games if folds[game] != fold]
        models.append(_fit([row for row in examples if folds[row[0]] != fold], train_games))
    rows, nonzero, missing = {}, [], {}
    for game in games:
        shard = by_game[game]
        deltas = torch.full((shard["run"]["decisions"],), torch.nan, dtype=torch.float32)
        reasons = {}
        for pair in shard["pairs"]:
            step = pair["step"]
            s, t = (_predict(models[folds[game]], pair[k]["endpoint"]) for k in ("student", "teacher"))
            if s is None or t is None or shard["run"]["capped"]:
                reasons[str(step)] = ("natural_game_cap" if shard["run"]["capped"] else
                                      "student_cap" if s is None else "teacher_cap")
                continue
            deltas[step] = t - s
            if deltas[step] != 0:
                nonzero.append((game, step))
        missing[game] = reasons
        rows[game] = {"delta": deltas, "permuted": deltas.clone()}
    order = list(range(len(nonzero)))
    random.Random(permutation_seed).shuffle(order)
    changed = 0
    for target, source in enumerate(order):
        game, step = nonzero[target]
        sg, si = nonzero[source]
        d = rows[game]["delta"][step]
        sign = rows[sg]["delta"][si].sign()
        rows[game]["permuted"][step] = d.abs() * sign
        changed += int(sign != d.sign())
    return {"identity": dict(identity), "source_sha256": {g: by_game[g]["sha256"] for g in games},
            "rows": rows, "fold_by_game": folds, "fold_seed": fold_seed,
            "fold_order": shuffled, "fold_models": models, "missing_reasons": missing,
            "permutation_seed": permutation_seed,
            "permutation": {"positions": [[g, i] for g, i in nonzero], "source_indices": order,
                            "changed": changed, "rate": changed / len(order) if order else None}}


def _auc(delta, observed):
    positive, negative = delta[observed == 1], delta[observed == -1]
    if not len(positive) or not len(negative):
        return None
    ordered = np.sort(negative)
    left = np.searchsorted(ordered, positive, side="left")
    right = np.searchsorted(ordered, positive, side="right")
    return float(np.mean((left + right) / (2 * len(negative))))


def _metrics(rows):
    valid = [r for r in rows if r["observed"] is not None]
    d = np.asarray([r["delta"] for r in valid])
    observed = np.asarray([r["observed"] for r in valid])
    out = {"pairs": len(valid),
           "zero_fraction": float(np.mean(observed == 0)) if valid else None,
           "net_gain": float(np.mean(observed)) if valid else None,
           "direction_auc": _auc(d, observed),
           "rescues": int(np.sum(observed == 1)), "harms": int(np.sum(observed == -1))}
    for side in ("student", "teacher"):
        live = [r[side] for r in rows if r[side]["live"] and r[side]["outcome"] is not None
                and r[side]["prediction"] is not None]
        out[side + "_live_count"] = len(live)
        for name in ("prediction", "constant"):
            key = side + ("_brier" if name == "prediction" else "_constant_brier")
            out[key] = float(np.mean([(r[name]-r["outcome"])**2 for r in live])) if live else None
    return out


def mechanism_report(g_shards, c_shards, *, bootstrap_seed, draws=20000):
    """Fit once on G, predict new C games, validate via complete paired C outcomes."""
    _seed(bootstrap_seed)
    if type(draws) is not int or draws <= 0:
        raise ValueError("positive grouped bootstrap budget required")
    g_identity, g = _panel(g_shards, "G")
    c_identity, c = _panel(c_shards, "C")
    if ({k: v for k, v in g_identity.items() if k != "panel"}
            != {k: v for k, v in c_identity.items() if k != "panel"} or set(g) & set(c)):
        raise ValueError("C must contain independent games under the same locked S0 identity")
    model = _fit(_natural_rows(g), sorted(g, key=int))
    rows, excluded = [], []
    cost = {"branches": 0, "decisions": 0, "replay_decisions": 0, "seconds": 0.0}
    by_game = {game: [] for game in sorted(c, key=int)}
    for game in by_game:
        for pair in c[game]["pairs"]:
            record = {"game": game, "step": pair["step"]}
            for side in ("student", "teacher"):
                br = pair[side]
                cost["branches"] += 1
                for key in ("decisions", "replay_decisions", "seconds"):
                    cost[key] += br[key]
                final = br["final"]["reason"]
                ep = br["endpoint"]
                record[side] = {"live": ep["reason"] == "horizon", "constant": model["constant"],
                                "prediction": _predict(model, ep),
                                "outcome": None if final == "cap" else int(final == "win")}
            s, t = record["student"], record["teacher"]
            if any(value is None for value in (s["outcome"], t["outcome"], s["prediction"], t["prediction"])):
                excluded.append({"game": game, "step": pair["step"], "reason": "branch_cap"})
                record["delta"] = record["observed"] = None
            else:
                record["delta"] = t["prediction"] - s["prediction"]
                record["observed"] = t["outcome"] - s["outcome"]
            rows.append(record)
            by_game[game].append(record)
    point = _metrics(rows)
    metric_keys = ("zero_fraction", "net_gain", "direction_auc", "student_brier",
                   "student_constant_brier", "teacher_brier", "teacher_constant_brier")
    rng = np.random.default_rng(bootstrap_seed)
    games = list(by_game)
    boot = {key: [] for key in metric_keys}
    for _ in range(draws):
        picks = rng.integers(0, len(games), size=len(games))
        estimate = _metrics([row for i in picks for row in by_game[games[i]]])
        for key in metric_keys:
            if estimate[key] is not None:
                boot[key].append(estimate[key])
    return {"g_identity": g_identity, "c_identity": c_identity,
            "g_sha256": {k: v["sha256"] for k, v in g.items()},
            "c_sha256": {k: v["sha256"] for k, v in c.items()}, "model": model,
            "metrics": point, "rows": rows, "excluded": excluded, "fork_cost": cost,
            "bootstrap_seed": bootstrap_seed, "bootstrap_game_order": games, "bootstrap_draws": draws,
            "intervals": {key: {"defined_draws": len(vals),
                                "ci": np.percentile(vals, [2.5, 97.5]).tolist() if vals else None}
                          for key, vals in boot.items()}}
