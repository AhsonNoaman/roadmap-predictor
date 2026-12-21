"""Threshold search on the tuning period only (cutoffs before TUNE_END).

Two settings are searched, each against a target that does not involve the
held-out period:
  - match_sim: request-level separation between Obsidian topics that the
    forum moved to "Feature archive" (implemented) and topics still open,
    using only topics created before TUNE_END (Youden's J = recall - false
    positive rate).
  - cluster_sim: ranking quality (AUC) of the transparent heuristic against
    the word-match labels on tuning cutoffs.
The chosen values are written to results/tuning.json; config.py holds the
frozen copy.
"""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd

from .backtest import build_panel, cutoffs_for
from .config import APPS, PARAMS, RESULTS, TUNE_END
from .load import read_processed
from .match import request_match_scores
from .metrics import auc
from .model import heuristic_score
from .text import Vectorizer, terms


def tune_match_sim(grid=(0.25, 0.30, 0.35, 0.40, 0.45, 0.50)) -> dict:
    req, rel = read_processed("obsidian")
    tune = req[req["created_at"] < pd.Timestamp(TUNE_END, tz="UTC")].reset_index(drop=True)
    docs = [terms(t, g) for t, g in zip(tune["title"], tune["tags"])]
    vec = Vectorizer(PARAMS.min_df, PARAMS.max_features).fit(docs)
    X = vec.transform(docs)
    best = request_match_scores(vec, X, docs, tune["created_at"].tolist(), rel, PARAMS)
    y = tune["archived"].to_numpy(bool)
    rows = []
    for t in grid:
        m = best >= t
        rows.append({"match_sim": t, "recall_archived": float(m[y].mean()),
                     "false_positive_open": float(m[~y].mean()),
                     "youden_j": float(m[y].mean() - m[~y].mean())})
    pick = max(rows, key=lambda r: (round(r["youden_j"], 2), r["match_sim"]))
    return {"auc_archived_vs_open": auc(best, y), "grid": rows, "chosen": pick["match_sim"],
            "n_topics": int(len(tune)), "n_archived": int(y.sum())}


def tune_cluster_sim(grid=(0.35, 0.45, 0.55), match_sim: float | None = None) -> dict:
    rows = []
    for cs in grid:
        p = replace(PARAMS, cluster_sim=cs, match_sim=match_sim or PARAMS.match_sim)
        aucs, sizes, n_themes = [], [], []
        for app in APPS:
            req, rel = read_processed(app)
            cuts = [c for c in cutoffs_for(app, rel, req, max(p.horizons)) if str(c)[:10] < TUNE_END]
            panel = build_panel(app, p, cutoffs=cuts, verbose=False)
            if panel.empty:
                continue
            for _, g in panel.groupby("cutoff"):
                aucs.append(auc(heuristic_score(g), g[f"hit_{p.primary_horizon}"]))
            sizes.append(panel["size"].mean())
            n_themes.append(len(panel))
        rows.append({"cluster_sim": cs, "mean_auc_tuning": float(np.nanmean(aucs)),
                     "mean_theme_size": float(np.mean(sizes)), "theme_rows": int(np.sum(n_themes))})
    # Rule: the tightest clustering whose AUC is within 0.01 of the best.
    # Tighter themes make more specific, checkable claims, and word-match
    # labels slightly favour big diffuse themes (more words, more matches).
    best = max(r["mean_auc_tuning"] for r in rows)
    pick = max((r for r in rows if r["mean_auc_tuning"] >= best - 0.01), key=lambda r: r["cluster_sim"])
    return {"grid": rows, "chosen": pick["cluster_sim"],
            "rule": "highest cluster_sim with tuning AUC within 0.01 of the best"}


def run() -> dict:
    m = tune_match_sim()
    c = tune_cluster_sim(match_sim=m["chosen"])
    out = {"tune_end": TUNE_END, "match_sim": m, "cluster_sim": c}
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "tuning.json", "w") as fh:
        json.dump(out, fh, indent=2)
    return out
