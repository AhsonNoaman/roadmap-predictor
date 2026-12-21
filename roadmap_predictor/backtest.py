"""Walk-forward backtest.

For each app and each quarterly cutoff T:
  1. cluster the requests created before T into themes;
  2. compute leakage-free features at T;
  3. label each theme: did a matching release-note bullet ship in (T, T+H]?
Then, walking forward through cutoffs, fit the model only on rows whose
horizon had closed by T, predict p for the themes at T and take the top k.
Baselines are scored with the same themes and the same matcher.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .cluster import build_themes
from .config import APPS, CUTOFF_RANGE, PARAMS, PROCESSED, RESULTS, TUNE_END, Params
from .features import FEATURES, theme_features
from .load import read_processed
from .match import outcomes
from .metrics import auc, bootstrap_ci, brier, calibration_table, precision_at_k
from .model import Logistic, heuristic_proba, heuristic_score


def cutoffs_for(app: str, releases: pd.DataFrame, requests: pd.DataFrame, horizon: int) -> list[pd.Timestamp]:
    start, end = CUTOFF_RANGE[app]
    out = []
    last_release = releases["date"].max()
    first_req = requests["created_at"].min()
    for T in pd.date_range(start, end, freq="QS", tz="UTC"):
        if T + pd.Timedelta(days=horizon) > last_release:
            continue
        if T - pd.Timedelta(days=365) < first_req:
            continue
        out.append(T)
    return out


def build_panel(app: str, params: Params = PARAMS, cutoffs=None, verbose: bool = True) -> pd.DataFrame:
    req, rel = read_processed(app)
    if cutoffs is None:
        cutoffs = cutoffs_for(app, rel, req, max(params.horizons))
    frames = []
    for T in cutoffs:
        th = build_themes(req, T, params)
        if not th.members:
            continue
        f = theme_features(th, rel, params)
        f.insert(0, "theme", range(len(th.members)))
        f.insert(0, "cutoff", str(T)[:10])
        f.insert(0, "app", app)
        f["label"] = th.labels
        f["area"] = th.areas if th.areas else ""
        f["keywords"] = [", ".join(k[:4]) for k in th.keywords]
        f["size"] = [len(m) for m in th.members]
        f["archived_members"] = [int(th.requests.loc[m, "archived"].sum()) for m in th.members]
        f["status_released_members"] = [
            int(th.requests.loc[m, "status_tags"].str.contains("released").sum()) for m in th.members]
        f["member_ids"] = [" ".join(str(x) for x in th.requests.loc[m, "id"].tolist()[:30]) for m in th.members]
        for H in params.horizons:
            o = outcomes(th, rel, H, params)
            f[f"hit_{H}"] = o["hit"].to_numpy()
            f[f"match_score_{H}"] = o["match_score"].to_numpy()
            if H == params.primary_horizon:
                f["match_text"] = o["match_text"].to_numpy()
                f["match_date"] = o["match_date"].to_numpy()
                f["match_url"] = o["match_url"].to_numpy()
        frames.append(f)
        if verbose:
            print(f"  {app} {str(T)[:10]}: {len(th.requests)} requests -> {len(th.members)} themes, "
                  f"hit_{params.primary_horizon} rate {f[f'hit_{params.primary_horizon}'].mean():.3f}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def walk_forward(panel: pd.DataFrame, params: Params = PARAMS, horizon: int | None = None) -> pd.DataFrame:
    """Add p (model probability) and method used, walking forward in time (pooled across apps)."""
    H = horizon or params.primary_horizon
    y_col = f"hit_{H}"
    panel = panel.copy()
    panel["cutoff_ts"] = pd.to_datetime(panel["cutoff"], utc=True)
    apps = sorted(panel["app"].unique())
    for a in apps:
        panel[f"app_{a}"] = (panel["app"] == a).astype(float)
    cols = FEATURES + [f"app_{a}" for a in apps[1:]]
    panel["p"] = np.nan
    panel["method"] = ""
    panel["train_rows"] = 0
    coefs = {}
    for T in sorted(panel["cutoff_ts"].unique()):
        T = pd.Timestamp(T)
        test = panel["cutoff_ts"] == T
        train = panel["cutoff_ts"] + pd.Timedelta(days=H) <= T
        tr = panel[train]
        if len(tr) >= 300 and tr[y_col].sum() >= 20:
            m = Logistic(l2=params.l2).fit(tr, tr[y_col].to_numpy(float), cols)
            panel.loc[test, "p"] = m.predict(panel[test])
            panel.loc[test, "method"] = "logistic"
            coefs[str(T)[:10]] = m.coefficients()
        else:
            for a in apps:
                sel = test & (panel["app"] == a)
                if sel.any():
                    panel.loc[sel, "p"] = heuristic_proba(panel[sel])
            panel.loc[test, "method"] = "heuristic"
        panel.loc[test, "train_rows"] = int(train.sum())
    panel.attrs["coefficients"] = coefs
    return panel


def _rank_scores(df: pd.DataFrame, strategy: str, seed: int = 0) -> np.ndarray:
    if strategy == "model":
        return df["p"].to_numpy(float)
    if strategy == "most_requested_all_time":
        return df["n_total"].to_numpy(float) + 1e-6 * df["n_90d"].to_numpy(float)
    if strategy == "most_requested_90d":
        return df["n_90d"].to_numpy(float) + 1e-6 * df["n_total"].to_numpy(float)
    if strategy == "team_recent_work":
        return df["team_adjacent"].to_numpy(float)
    if strategy == "heuristic":
        return heuristic_score(df)
    if strategy == "random":
        return np.random.default_rng(seed).random(len(df))
    raise ValueError(strategy)


STRATEGIES = ["model", "most_requested_all_time", "most_requested_90d", "team_recent_work", "random"]


def evaluate(scored: pd.DataFrame, params: Params = PARAMS, horizon: int | None = None,
             period: str = "test") -> dict:
    H = horizon or params.primary_horizon
    y_col = f"hit_{H}"
    df = scored.copy()
    if period == "test":
        df = df[df["cutoff"] >= TUNE_END]
    elif period == "tune":
        df = df[df["cutoff"] < TUNE_END]
    out = {}
    for app in ["pooled"] + sorted(df["app"].unique()):
        d = df if app == "pooled" else df[df["app"] == app]
        if d.empty:
            continue
        groups = list(d.groupby(["app", "cutoff"]))
        res = {"cutoffs": int(d["cutoff"].nunique()), "theme_rows": int(len(d)),
               "base_rate": float(d[y_col].mean())}
        per_cut_base = [g[y_col].mean() for _, g in groups]
        for s in STRATEGIES:
            seeds = range(params.random_seeds) if s == "random" else [0]
            vals = []
            for _, g in groups:
                vals.append(np.mean([precision_at_k(_rank_scores(g, s, seed), g[y_col], params.top_k)
                                     for seed in seeds]))
            res[f"precision_at_{params.top_k}_{s}"] = float(np.mean(vals))
            if s == "model":
                res["precision_ci95_model"] = bootstrap_ci(vals)
                res["per_cutoff_precision_model"] = [float(v) for v in vals]
        res["lift_model_vs_base_rate"] = res[f"precision_at_{params.top_k}_model"] / max(np.mean(per_cut_base), 1e-9)
        res["lift_model_vs_random"] = res[f"precision_at_{params.top_k}_model"] / max(res[f"precision_at_{params.top_k}_random"], 1e-9)
        res["auc_model"] = auc(d["p"], d[y_col])
        res["auc_most_requested_all_time"] = auc(d["n_total"], d[y_col])
        res["auc_team_recent_work"] = auc(d["team_adjacent"], d[y_col])
        res["brier_model"] = brier(d["p"], d[y_col])
        res["brier_base_rate_constant"] = brier(np.full(len(d), d[y_col].mean()), d[y_col])
        res["predictions_scored"] = int(sum(min(params.top_k, len(g)) for _, g in groups))
        out[app] = res
    return out


def top_k_predictions(scored: pd.DataFrame, params: Params = PARAMS) -> pd.DataFrame:
    rows = []
    for (app, cut), g in scored.groupby(["app", "cutoff"]):
        g = g.sort_values("p", ascending=False).head(params.top_k)
        g = g.assign(rank=range(1, len(g) + 1))
        rows.append(g)
    cols = ["app", "cutoff", "rank", "label", "keywords", "size", "n_total", "n_90d", "n_180d",
            "team_adjacent", "p", "method"] + [f"hit_{H}" for H in params.horizons] + \
           ["match_text", "match_date", "match_url", "archived_members", "member_ids"]
    return pd.concat(rows, ignore_index=True)[cols]


def run(params: Params = PARAMS, apps=APPS, verbose: bool = True) -> dict:
    os.makedirs(RESULTS, exist_ok=True)
    panels = []
    for app in apps:
        if verbose:
            print(f"[{app}] building themes per cutoff")
        p = build_panel(app, params, verbose=verbose)
        if not p.empty:
            panels.append(p)
    panel = pd.concat(panels, ignore_index=True)
    summary = {"params": {k: v for k, v in params.__dict__.items() if k != "extra"}, "tune_end": TUNE_END}
    scored_primary = None
    for H in params.horizons:
        scored = walk_forward(panel, params, H)
        summary[f"h{H}"] = {
            "test": evaluate(scored, params, H, "test"),
            "tune": evaluate(scored, params, H, "tune"),
            "coefficients_last": list(scored.attrs["coefficients"].items())[-1] if scored.attrs["coefficients"] else None,
        }
        if H == params.primary_horizon:
            scored_primary = scored
            cal = calibration_table(scored[scored["cutoff"] >= TUNE_END]["p"],
                                    scored[scored["cutoff"] >= TUNE_END][f"hit_{H}"])
            cal.to_csv(os.path.join(RESULTS, "calibration.csv"), index=False)
    scored_primary.drop(columns=["cutoff_ts"]).to_pickle(os.path.join(PROCESSED, "scored_panel.pkl"))
    top_k_predictions(scored_primary, params).to_csv(os.path.join(RESULTS, "predictions_backtest.csv"), index=False)
    with open(os.path.join(RESULTS, "backtest_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=_json_default)
    return summary


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, tuple):
        return list(o)
    return str(o)
