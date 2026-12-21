"""Scoring helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd


def precision_at_k(scores, y, k: int) -> float:
    scores = np.asarray(scores, float)
    y = np.asarray(y, float)
    if len(y) == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")[:k]
    return float(y[order].mean())


def auc(scores, y) -> float:
    """Probability a random hit outranks a random miss (ties count half)."""
    s = np.asarray(scores, float)
    y = np.asarray(y, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = pd.Series(allv).rank(method="average").to_numpy()
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def brier(p, y) -> float:
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    return float(np.mean((p - y) ** 2)) if len(y) else float("nan")


def calibration_table(p, y, bins: int = 10) -> pd.DataFrame:
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.sum() == 0:
            continue
        rows.append({"bin": b + 1, "n": int(m.sum()), "mean_predicted": float(p[m].mean()),
                     "observed_rate": float(y[m].mean())})
    return pd.DataFrame(rows)


def bootstrap_ci(values, n: int = 2000, seed: int = 0, alpha: float = 0.05):
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))
