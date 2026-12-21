"""Live predictions: cluster requests up to a date, score themes, write claims.

The model is trained on every backtest row whose outcome window has closed by
the as-of date (the same walk-forward rule as the backtest).
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd

from .cluster import build_themes
from .config import APP_NAMES, PARAMS, PROCESSED, Params
from .features import FEATURES, theme_features
from .ledger import append, save_vectorizer
from .llm import name_theme
from .load import read_processed
from .match import match_matrix
from .model import Logistic


def _training_rows(as_of: pd.Timestamp, params: Params) -> pd.DataFrame:
    path = PROCESSED / "scored_panel.pkl"
    if not os.path.exists(path):
        raise FileNotFoundError("run the backtest first (it builds the training panel)")
    panel = pd.read_pickle(path)
    H = params.primary_horizon
    ts = pd.to_datetime(panel["cutoff"], utc=True)
    return panel[ts + pd.Timedelta(days=H) <= as_of].copy()


def predict(app: str, as_of: str, params: Params = PARAMS, k: int | None = None,
            write: bool = False, min_recent: int = 0) -> pd.DataFrame:
    k = k or params.top_k
    T = pd.Timestamp(as_of, tz="UTC")
    req, rel = read_processed(app)
    train = _training_rows(T, params)
    apps = sorted(train["app"].unique())
    for a in apps:
        train[f"app_{a}"] = (train["app"] == a).astype(float)
    cols = FEATURES + [f"app_{a}" for a in apps[1:]]
    model = Logistic(l2=params.l2).fit(train, train[f"hit_{params.primary_horizon}"].to_numpy(float), cols)

    th = build_themes(req, T, params)
    f = theme_features(th, rel, params)
    for a in apps:
        f[f"app_{a}"] = float(a == app)
    f["p"] = model.predict(f)
    f["label"] = th.labels
    f["keywords"] = [", ".join(kw[:4]) for kw in th.keywords]
    f["theme"] = range(len(th.members))
    # Live claims should be specific and still open: people asked for it in the
    # last year, and nothing in the last two years of release notes already
    # matches it (otherwise the claim would be about an area, not an ask).
    past = rel[(rel["date"] >= T - pd.Timedelta(days=730)) & (rel["date"] < T)
               & (~rel["is_bugfix"]) & (~rel["is_heading_like"])].reset_index(drop=True)
    S, K = match_matrix(th, past, params)
    f["delivered_before"] = np.where(K, S, 0).max(1) if S.shape[1] else 0.0
    f["already_delivered"] = f["delivered_before"] >= params.match_sim
    # Same rule as the backtest: the model's top k, no extra filters (the
    # backtest numbers only describe this exact rule). already_delivered is
    # recorded so a reader can see when a claim overlaps recent work.
    live = f[f["n_365d"] >= min_recent]
    live = live.sort_values("p", ascending=False).head(k).copy()
    from .learn import verified_probability
    live["p_progress"] = verified_probability(live["p"].to_numpy(), "progress")
    live["p_exact"] = verified_probability(live["p"].to_numpy(), "exact")
    deadline = (T + pd.Timedelta(days=params.primary_horizon)).date().isoformat()
    vocab = th.vectorizer.terms_of()
    records = []
    for _, r in live.iterrows():
        idx = th.members[int(r["theme"])]
        cen = th.centroids[int(r["theme"])]
        central = idx[np.argsort(-(th.X[idx] @ cen))][:6]
        titles = th.requests.loc[central, "title"].tolist()
        name = name_theme(titles) or r["label"]
        top = np.argsort(-cen)[:25]
        rec = {
            "id": hashlib.sha1(f"{app}|{as_of}|{'|'.join(titles)}".encode()).hexdigest()[:12],
            "created_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
            "as_of": T.date().isoformat(),
            "app": app,
            "claim": f"{APP_NAMES[app]} ships at least part of \"{name}\" by {deadline}",
            "theme_name": name,
            "deadline": deadline,
            # calibrated to blind-judged outcomes in the 2023-26 backtest
            "probability": round(float(r["p_progress"]), 3),
            "probability_exact_ask": round(float(r["p_exact"]), 3),
            "model_score": round(float(r["p"]), 3),
            "requests_total": int(r["n_total"]),
            "requests_last_180d": int(r["n_180d"]),
            "overlaps_recent_release_notes": bool(r["already_delivered"]),
            "example_requests": titles[:3],
            "evidence_topic_ids": [int(x) for x in th.requests.loc[idx, "id"].tolist()[:50]],
            "keywords": th.keywords[int(r["theme"])],
            "centroid": {vocab[j]: round(float(cen[j]), 5) for j in top if cen[j] > 0},
            "model": {"type": "logistic", "train_rows": int(len(train)),
                      "coefficients": {c: round(v, 4) for c, v in model.coefficients().items()}},
        }
        records.append(rec)
    if write and records:
        vpath = save_vectorizer(th.vectorizer, app, T.date().isoformat())
        for rec in records:
            rec["vectorizer"] = vpath
        append(records)
    live["claim"] = [r["claim"] for r in records]
    live["deadline"] = deadline
    return live
