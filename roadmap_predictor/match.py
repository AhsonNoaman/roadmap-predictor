"""Decide whether a release-note bullet delivers a theme.

A bullet matches a theme when both hold:
  1. cosine(theme centroid, bullet) >= match_sim, and
  2. the bullet contains at least one of the theme's distinctive keywords
     (a top centroid term with idf >= keyword_min_idf).
Rule 2 stops generic overlap ("improve search performance" vs "search in PDFs")
from counting. Bug-fix bullets never count as shipping a requested feature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PARAMS, Params
from .text import terms


def bullet_terms(rel: pd.DataFrame) -> list[list[str]]:
    return [terms(t) for t in rel["text"]]


def distinctive(keywords: list[str], vec, min_idf: float) -> set[str]:
    out = set()
    for k in keywords:
        j = vec.vocab.get(k)
        if j is not None and vec.idf[j] >= min_idf:
            out.add(k)
    return out


def match_matrix(themes, rel: pd.DataFrame, params: Params = PARAMS):
    """Return (S, K): cosine scores and keyword-rule booleans, shape (themes x bullets)."""
    if len(rel) == 0 or len(themes.members) == 0:
        k = len(themes.members)
        return np.zeros((k, 0), np.float32), np.zeros((k, 0), bool)
    bt = bullet_terms(rel)
    B = themes.vectorizer.transform(bt)
    S = themes.centroids @ B.T
    bsets = [set(t) for t in bt]
    K = np.zeros(S.shape, dtype=bool)
    for i, kw in enumerate(themes.keywords):
        d = distinctive(kw, themes.vectorizer, params.keyword_min_idf)
        if not d:
            continue
        for j, bs in enumerate(bsets):
            if d & bs:
                K[i, j] = True
    return S, K


def outcomes(themes, releases: pd.DataFrame, horizon_days: int, params: Params = PARAMS) -> pd.DataFrame:
    """For each theme: did a matching non-bug-fix bullet ship in (T, T+H]?"""
    T = themes.cutoff
    end = T + pd.Timedelta(days=horizon_days)
    rel = releases[(releases["date"] > T) & (releases["date"] <= end) & (~releases["is_bugfix"]) & (~releases["is_heading_like"])]
    rel = rel.reset_index(drop=True)
    S, K = match_matrix(themes, rel, params)
    eff = np.where(K, S, 0.0)
    rows = []
    for i in range(len(themes.members)):
        if eff.shape[1] == 0:
            rows.append({"hit": False, "match_score": 0.0, "match_text": "", "match_date": "", "match_url": ""})
            continue
        j = int(np.argmax(eff[i]))
        sc = float(eff[i, j])
        hit = sc >= params.match_sim
        rows.append({
            "hit": bool(hit),
            "match_score": round(sc, 4),
            "match_text": rel.loc[j, "text"] if hit else "",
            "match_date": str(rel.loc[j, "date"])[:10] if hit else "",
            "match_url": rel.loc[j, "url"] if hit else "",
        })
    return pd.DataFrame(rows)


def request_match_scores(vec, X: np.ndarray, req_terms: list[list[str]], created, releases: pd.DataFrame,
                         params: Params = PARAMS) -> np.ndarray:
    """Best matcher score for each single request against any later non-bug-fix bullet.

    Used to calibrate the matcher against an independent label (Obsidian's
    'Feature archive' = implemented), not by the predictor.
    """
    rel = releases[~releases["is_bugfix"] & ~releases["is_heading_like"]].reset_index(drop=True)
    bt = bullet_terms(rel)
    B = vec.transform(bt)
    bsets = [set(t) for t in bt]
    dates = rel["date"].values
    best = np.zeros(X.shape[0], np.float32)
    S = X @ B.T
    inv = vec.terms_of()
    for i in range(X.shape[0]):
        d = distinctive(_top_terms(X[i], inv, params.keyword_top_n), vec, params.keyword_min_idf)
        if not d:
            continue
        later = dates > np.datetime64(pd.Timestamp(created[i]).tz_convert(None))
        ok = np.array([bool(d & bs) for bs in bsets]) & later
        if ok.any():
            best[i] = float(S[i][ok].max())
    return best


def _top_terms(v: np.ndarray, inv: list, n: int) -> list[str]:
    top = np.argsort(-v)[:n]
    return [inv[j] for j in top if v[j] > 0]
