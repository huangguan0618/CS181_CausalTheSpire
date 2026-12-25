"""Paired action audit and game-held-out prediction. Supply features on a frozen scale.

Columns are normalized log KL, normalized absolute value gap, macro, disagree.
Rows must be sampled without conditioning on realized baseline wins or losses.
"""
import numpy as np


_METRICS = ("positive", "negative", "flip", "net")


def _features(X):
    x = np.asarray(X, dtype=float)
    if (x.ndim != 2 or x.shape[1] != 4 or not np.isfinite(x).all()
            or np.any(x < 0) or np.any(x > 1.000001)
            or not np.isin(x[:, 2:], [0, 1]).all()):
        raise ValueError("expected [KL, gap, macro, disagree] on [0,1] with binary flags")
    return x


def _data(X, delta, groups):
    x = _features(X)
    y = np.asarray(delta, dtype=float)
    ids = np.asarray(groups)
    if (not len(x) or y.shape != (len(x),) or ids.shape != y.shape
            or not np.isin(y, [-1, 0, 1]).all()):
        raise ValueError("expected one paired delta (-1, 0, 1) and game id per row")
    keys, g = np.unique(ids.astype(str), return_inverse=True)
    return x, y, g, len(keys)


def _contrast(values, g, games, bins, seed):
    """Resample whole games jointly across tails, conditioning on fixed score bins."""
    if not (np.any(bins == 1) and np.any(bins == 5)):
        return None
    grouped = np.zeros((games, 2, 5))
    for j, b in enumerate([1, 5]):
        mask = bins == b
        np.add.at(grouped[:, j], g[mask], np.column_stack((np.ones(mask.sum()), values[mask])))
    total = grouped.sum(axis=0)
    means = total[:, 1:] / total[:, :1]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(40):
        batch = rng.integers(0, games, size=(50, games))
        sums = grouped[batch].sum(axis=1)
        present = sums[(sums[:, :, 0] > 0).all(axis=1)]
        rates = present[:, :, 1:] / present[:, :, :1]
        draws.append(rates[:, 1] - rates[:, 0])
    draws = np.concatenate(draws)
    result = {"bootstrap_valid": len(draws), "bootstrap_attempted": 2000}
    for k, name in enumerate(_METRICS):
        result[name] = {
            "estimate": float(means[1, k] - means[0, k]),
            "ci95": (np.quantile(draws[:, k], [.025, .975]).tolist()
                     if len(draws) >= 1900 and (grouped[:, :, 0] > 0).sum(axis=0).min() >= 2 else None),
        }
    return result


def audit(X, delta, groups, seed=42):
    """Descriptive association of leverage with realized paired differences."""
    x, y, g, games = _data(X, delta, groups)
    score = (x @ [.60, .20, .15, .05]).astype(np.float32)
    unique, index, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - .5 * counts) / len(score)
    bins = 1 + np.floor(5 * ranks[index]).astype(int)
    values = np.column_stack((y == 1, y == -1, np.abs(y), y))
    rows = []
    for q in range(1, 6):
        mask = bins == q
        row = {"q": q, "n": int(mask.sum()), "games": len(np.unique(g[mask])),
               "score_range": [float(score[mask].min()), float(score[mask].max())] if mask.any() else None}
        for k, name in enumerate(_METRICS):
            row[name] = float(values[mask, k].mean()) if mask.any() else None
        rows.append(row)
    return {
        "n": len(y), "games": games, "unique_scores": len(unique), "bins": rows,
        "high_minus_low": _contrast(values, g, games, bins, seed),
        "bootstrap_seed": seed,
        "units": "Node-weighted proportions. Net = positive minus negative. Multiply by 100 for pp.",
        "ties": "Float32 Leverage ties share a percentile midpoint. Empty quintiles retained.",
        "limits": ("Sampled paired outcomes under a fixed continuation policy. Flip depends on "
                   "how future randomness is paired. Score association does not identify the effect "
                   "of training weights. Q5 minus Q1 percentile intervals resample games with fixed "
                   "bins, conditional on both tails present. Sparse tails and rare flips are unstable."),
    }


def _prob(x, coef):
    # Stable three-class softmax, unchanged outcome as reference.
    z = np.zeros((len(x), 3))
    z[:, [0, 2]] = x @ coef[:, 1:].T + coef[:, 0]
    z -= z.max(axis=1, keepdims=True)
    np.exp(z, out=z)
    return z / z.sum(axis=1, keepdims=True)


def _fit(x, y):
    # Ridge on intercept too, so even a missing class has a finite solution.
    design = np.column_stack((np.ones(len(x)), x))
    target = np.column_stack((y == -1, y == 1))
    coef = np.zeros((2, 5))

    def loss(w):
        z = design @ w.T
        return np.sum(np.logaddexp(0, np.logaddexp(z[:, 0], z[:, 1]))) - (target*z).sum() + .5*(w*w).sum()

    for _ in range(50):
        p = _prob(x, coef)[:, [0, 2]]
        gradient = (p - target).T @ design + coef
        if np.abs(gradient).max() < 1e-7:
            break
        h = np.eye(10).reshape(2, 5, 2, 5)
        for j in range(2):
            for k in range(2):
                w = p[:, j] * ((j == k) - p[:, k])
                h[j, :, k, :] += design.T @ (w[:, None] * design)
        step = np.linalg.solve(h.reshape(10, 10), gradient.ravel()).reshape(2, 5)
        old = loss(coef)
        while loss(coef - step) > old and np.abs(step).max() > 1e-10:
            step *= .5
        coef -= step
    return coef


def _metrics(p, y):
    target = y[:, None] == np.array([-1, 0, 1])
    return {"net_mse": float(np.mean((p[:, 2] - p[:, 0] - y)**2)),
            "flip_brier": float(np.mean((1 - p[:, 1] - np.abs(y))**2)),
            "multiclass_brier": float(np.mean(np.sum((p-target)**2, axis=1)))}


def fit_effect(X, delta, groups):
    """Estimate paired net gain. Validate on held-out games, then refit on the audit pool."""
    x, y, g, games = _data(X, delta, groups)
    if games < 2:
        raise ValueError("need at least two games for grouped validation")
    folds = min(5, games)
    fold_id = (np.random.default_rng(42).permutation(games) % folds)[g]
    oof = np.empty((len(y), 3))
    constant = np.empty_like(oof)
    for k in range(folds):
        test = fold_id == k
        oof[test] = _prob(x[test], _fit(x[~test], y[~test]))
        constant[test] = np.mean(y[~test, None] == np.array([-1, 0, 1]), axis=0)
    return {"kind": "ridge_multinomial_v1", "coef": _fit(x, y).tolist(),
            "n": len(y), "games": games, "labels": [-1, 0, 1],
            "validation": {"game_folds": folds, "seed": 42, "model": _metrics(oof, y),
                           "constant": _metrics(constant, y),
                           "scope": "OOF node scores, smaller is better. Final fit uses all audit games."}}


def predict_effect(model, X):
    """Predict net win probability gain. Identical greedy actions have zero intervention."""
    x = _features(X)
    coef = np.asarray(model["coef"], dtype=float)
    if model["kind"] != "ridge_multinomial_v1" or coef.shape != (2, 5) or not np.isfinite(coef).all():
        raise ValueError("invalid effect model")
    p = _prob(x, coef)
    return (p[:, 2] - p[:, 0]) * x[:, 3]
