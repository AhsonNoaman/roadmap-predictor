"""Leakage-free inputs for each theme at a cutoff T.

Demand signals come only from when requests were created. Vote, reply and view
counts are deliberately not used: the forum shows today's totals, which
include votes cast after T (and often after the feature shipped).

Team signal: how close the theme is to what the team shipped in the
`adjacent_days` before T. Teams ship in streams, so recent related work is
information a competitor really has at time T.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cluster import LeakageError
from .config import PARAMS, Params
from .match import match_matrix

FEATURES = [
    "log_n_total", "log_n_90d", "log_n_180d", "log_n_365d", "log_momentum",
    "log_age_days", "log_days_since_last", "team_adjacent", "team_adjacent_count",
    "team_matched_recent", "log_area_recent", "log_title_terms",
]


def theme_features(themes, releases: pd.DataFrame, params: Params = PARAMS) -> pd.DataFrame:
    T = themes.cutoff
    created = themes.requests["created_at"]
    if (created >= T).any():
        raise LeakageError("request after cutoff in feature input")
    days_before = ((T - created).dt.total_seconds() / 86400.0).to_numpy()

    start = T - pd.Timedelta(days=params.adjacent_days)
    recent = releases[(releases["date"] >= start) & (releases["date"] < T) & (~releases["is_bugfix"]) & (~releases["is_heading_like"])]
    recent = recent.reset_index(drop=True)
    if (recent["date"] >= T).any():
        raise LeakageError("release after cutoff in feature input")
    S, K = match_matrix(themes, recent, params)
    from .text import terms as _terms
    recent_sets = [set(_terms(t)) for t in recent["text"]]
    areas = themes.areas or [""] * len(themes.members)

    rows = []
    for i, idx in enumerate(themes.members):
        d = days_before[idx]
        n_total = len(d)
        n90 = int((d <= 90).sum())
        n180 = int((d <= 180).sum())
        n365 = int((d <= 365).sum())
        prior180 = int(((d > 180) & (d <= 360)).sum())
        sims = S[i] if S.shape[1] else np.zeros(0)
        rows.append({
            "n_total": n_total, "n_90d": n90, "n_180d": n180, "n_365d": n365,
            "age_days": float(d.max()), "days_since_last": float(d.min()),
            "log_n_total": np.log1p(n_total),
            "log_n_90d": np.log1p(n90),
            "log_n_180d": np.log1p(n180),
            "log_n_365d": np.log1p(n365),
            "log_momentum": np.log((n180 + 1) / (prior180 + 1)),
            "log_age_days": np.log1p(d.max()),
            "log_days_since_last": np.log1p(d.min()),
            "team_adjacent": float(sims.max()) if len(sims) else 0.0,
            "team_adjacent_count": float(np.log1p((sims >= params.adjacent_sim).sum())) if len(sims) else 0.0,
            "team_matched_recent": float(((sims >= params.match_sim) & K[i]).any()) if len(sims) else 0.0,
            # how much the team shipped in this product area lately (area = most common area term)
            "log_area_recent": float(np.log1p(sum(1 for bs in recent_sets if areas[i] and areas[i] in bs))),
            # specific asks have more distinct words than "Improve the UI"
            "log_title_terms": float(np.log1p(len(set(_terms(themes.labels[i]))))),
        })
    return pd.DataFrame(rows)
