"""v3: learn from verified outcomes.

The walk-forward model in backtest.py learns from word-match labels, which
measure "this product area was active", not "this ask shipped". Here the
model learns from blind-judged outcomes instead:

  * Training set: a judged sample from cutoffs whose 180-day window closed
    before the test period (cutoffs <= 2022-07-01). Per cutoff: 40 random asks
    plus the top 15 of each ranking strategy.
  * Target: the judge said "shipped" or "partial" (something toward this ask
    shipped within 180 days).
  * L2 strength chosen by leave-one-cutoff-out CV inside the training set.
  * The fitted model is frozen in results/model_v3.json and applied, unchanged,
    to every test cutoff (2023-01-01 on). Nothing from the test period is used.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import PARAMS, PROCESSED, RESULTS, Params
from .features import FEATURES
from .judge import TRAIN_MAX_CUTOFF, evaluation_set, load_judgments
from .metrics import auc
from .model import Logistic

L2_GRID = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0)


def _cols(df: pd.DataFrame) -> list[str]:
    return FEATURES + ["app_homeassistant", "app_obsidian"]


def _add_dummies(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for a in ("homeassistant", "obsidian"):
        df[f"app_{a}"] = (df["app"] == a).astype(float)
    return df


def training_rows(scored: pd.DataFrame, params: Params = PARAMS) -> pd.DataFrame:
    J = load_judgments()
    ev = evaluation_set(scored, params, "train", random_n=40, top_k=15)
    ev["verdict"] = ev["item_id"].map(lambda i: J.get(i, {}).get("verdict"))
    ev = ev.dropna(subset=["verdict"])
    rows = scored.merge(ev[["app", "cutoff", "theme", "verdict", "picked_by"]], on=["app", "cutoff", "theme"])
    rows["y"] = rows["verdict"].isin(["shipped", "partial"]).astype(float)
    rows["y_strict"] = rows["verdict"].eq("shipped").astype(float)
    return _add_dummies(rows)


def choose_l2(tr: pd.DataFrame) -> tuple[float, list]:
    cols = _cols(tr)
    res = []
    for l2 in L2_GRID:
        preds = np.zeros(len(tr))
        for c in tr["cutoff"].unique():
            te = (tr["cutoff"] == c).to_numpy()
            m = Logistic(l2=l2).fit(tr[~te], tr.loc[~te, "y"].to_numpy(), cols)
            preds[te] = m.predict(tr[te])
        res.append({"l2": l2, "cv_auc": auc(preds, tr["y"])})
    best = max(res, key=lambda r: r["cv_auc"])
    return best["l2"], res


def fit(params: Params = PARAMS) -> dict:
    scored = pd.read_pickle(PROCESSED / "scored_panel.pkl")
    tr = training_rows(scored, params)
    l2, grid = choose_l2(tr)
    m = Logistic(l2=l2).fit(tr, tr["y"].to_numpy(), _cols(tr))
    allrows = _add_dummies(scored)
    scored["p_v3"] = m.predict(allrows)
    scored.to_pickle(PROCESSED / "scored_panel.pkl")
    out = {
        "trained_on": {"cutoffs_up_to": TRAIN_MAX_CUTOFF, "rows": int(len(tr)),
                       "positives_shipped_or_partial": int(tr["y"].sum()),
                       "positives_shipped": int(tr["y_strict"].sum()),
                       "random_rows": int(tr["picked_by"].str.contains("random_sample").sum())},
        "target": "judge verdict shipped or partial within 180 days",
        "l2_cv": grid, "l2": l2,
        "coefficients_standardised": m.coefficients(),
        "mu": dict(zip(m.cols, map(float, m.mu))), "sd": dict(zip(m.cols, map(float, m.sd))),
    }
    with open(RESULTS / "model_v3.json", "w") as fh:
        json.dump(out, fh, indent=2)
    return out


def fit_verified_calibration(params: Params = PARAMS) -> dict:
    """Map the model's word-match probability p to verified outcome rates.

    Fitted on every judged item from the held-out period (random sample and
    every strategy's picks), as a one-feature logistic on logit(p). Used only
    to state probabilities on live claims, which are about the future; the
    backtest numbers never use it.
    """
    scored = pd.read_pickle(PROCESSED / "scored_panel.pkl")
    J = load_judgments()
    ev = evaluation_set(scored, params, "test")
    ev["verdict"] = ev["item_id"].map(lambda i: J.get(i, {}).get("verdict"))
    ev = ev.dropna(subset=["verdict"])
    rows = scored.merge(ev[["app", "cutoff", "theme", "verdict"]], on=["app", "cutoff", "theme"])
    p = rows["p"].clip(1e-4, 1 - 1e-4)
    rows["logit_p"] = np.log(p / (1 - p))
    out = {"fitted_on_items": int(len(rows))}
    for name, y in (("progress", rows["verdict"].isin(["shipped", "partial"])),
                    ("exact", rows["verdict"].eq("shipped"))):
        m = Logistic(l2=0.1).fit(rows, y.to_numpy(float), ["logit_p"])
        out[name] = {"intercept": float(m.w[0]), "slope_per_sd": float(m.w[1]),
                     "mu": float(m.mu[0]), "sd": float(m.sd[0]), "positives": int(y.sum())}
    with open(RESULTS / "calibration_verified.json", "w") as fh:
        json.dump(out, fh, indent=2)
    return out


def verified_probability(p: np.ndarray, which: str = "progress") -> np.ndarray:
    with open(RESULTS / "calibration_verified.json") as fh:
        c = json.load(fh)[which]
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    z = (np.log(p / (1 - p)) - c["mu"]) / c["sd"]
    return 1.0 / (1.0 + np.exp(-(c["intercept"] + c["slope_per_sd"] * z)))
