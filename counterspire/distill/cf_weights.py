"""Same-observation full-data arms. Fit scales only on the training trajectories."""
import numpy as np

from .cf_effect import predict_effect


def scales(kl, values):
    gap = np.abs(values[:, 0] - values[:, 1])
    if not np.isfinite(kl).all() or not np.isfinite(gap).all():
        raise ValueError("invalid collection metadata")
    return [max(float(np.quantile(v, q)), 1e-6) for v, q in ((kl, .99), (gap, .95))]


def features(kl, values, macro, disagree, caps):
    gap = np.abs(values[:, 0] - values[:, 1])
    return np.column_stack((np.log1p(np.minimum(kl, caps[0])) / np.log1p(caps[0]),
                            np.minimum(gap / caps[1], 1), macro, disagree))


def weights(arrays, experiment):
    caps = experiment["caps"]
    if not np.allclose(scales(*arrays[:2]), caps, rtol=1e-6, atol=1e-10):
        raise ValueError("training feature scale changed")
    x = features(*arrays, caps)
    gain = np.maximum(0., predict_effect(experiment["model"], x))
    # Positive predictions only. No intervention for identical actions.
    cap = max(1e-6, float(np.quantile(gain[gain > 0], .95))) if gain.any() else 1.
    leverage = (0.60*x[:, 0] + 0.20*x[:, 1] + 0.15*x[:, 2] + 0.05*x[:, 3])
    return {1: None, 2: (.5 + 2*x[:, 0]).astype(np.float32),
            3: (.5 + 2*leverage).astype(np.float32),
            4: (.5 + 2*np.minimum(1., gain / cap)).astype(np.float32)}
