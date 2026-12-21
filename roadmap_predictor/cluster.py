"""Group feature requests into themes, using only what existed at the cutoff.

Method: TF-IDF vectors of titles (+ tag words), cosine similarity, then a
greedy density clustering. The request with the most close neighbours becomes
a theme centre and takes its unassigned neighbours; repeat. Unlike connected
components this does not chain unrelated requests together through a long
path of weak links.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import PARAMS, Params
from .text import Vectorizer, terms


class LeakageError(AssertionError):
    pass


@dataclass
class Themes:
    cutoff: pd.Timestamp
    requests: pd.DataFrame          # requests used (all created before cutoff)
    vectorizer: Vectorizer
    X: np.ndarray                   # request vectors (n x V)
    members: list                   # list of np.ndarray of row indices into `requests`
    centroids: np.ndarray           # (k x V), L2-normalised
    keywords: list                  # list of list[str]
    labels: list                    # medoid title per theme
    areas: list = None              # product area per theme (most common area term), "ask" unit only
    area_terms: set = None          # high-frequency "area" terms at this cutoff


def neighbours(X: np.ndarray, threshold: float, block: int = 2048) -> list[np.ndarray]:
    n = X.shape[0]
    out: list[np.ndarray] = []
    for s in range(0, n, block):
        S = X[s:s + block] @ X.T
        for i in range(S.shape[0]):
            row = S[i]
            idx = np.nonzero(row >= threshold)[0]
            out.append(idx[idx != s + i])
    return out


def greedy_cluster(nbrs: list[np.ndarray]) -> np.ndarray:
    n = len(nbrs)
    assign = np.full(n, -1, dtype=np.int64)
    order = sorted(range(n), key=lambda i: (-len(nbrs[i]), i))
    cid = 0
    for i in order:
        if assign[i] != -1:
            continue
        assign[i] = cid
        for j in nbrs[i]:
            if assign[j] == -1:
                assign[j] = cid
        cid += 1
    return assign


def area_terms_of(docs: list[list[str]], top_n: int) -> set:
    """The most common terms in the forum at T: product areas ("graph view", "publish").

    Short request titles are dominated by the area they are about, so plain
    TF-IDF lumps every graph-view request into one blob. Separating the area
    from the rest of the title lets us group requests that ask for the same
    specific thing.
    """
    from collections import Counter
    df = Counter()
    for d in docs:
        df.update(set(d))
    return {t for t, _ in df.most_common(top_n)}


def coherent_cluster(nbrs: list[np.ndarray], R: np.ndarray, min_mean_sim: float) -> np.ndarray:
    """Greedy clustering that resists hubs.

    A short title ("Outline view") is close to every longer title that mentions
    its one word, so plain greedy clustering turns it into a hub that swallows
    unrelated asks. Here a neighbour joins a cluster only if it is, on average,
    close to everyone already in it.
    """
    n = len(nbrs)
    assign = np.full(n, -1, dtype=np.int64)
    order = sorted(range(n), key=lambda i: (-len(nbrs[i]), i))
    cid = 0
    for i in order:
        if assign[i] != -1:
            continue
        assign[i] = cid
        mem = [i]
        cand = [j for j in nbrs[i] if assign[j] == -1]
        if cand:
            sims = R[cand] @ R[i]
            for j in [cand[k] for k in np.argsort(-sims)]:
                if (R[mem] @ R[j]).mean() >= min_mean_sim:
                    assign[j] = cid
                    mem.append(j)
        cid += 1
    return assign


def build_themes(requests: pd.DataFrame, cutoff, params: Params = PARAMS) -> Themes:
    if params.unit == "ask":
        return build_asks(requests, cutoff, params)
    return _build_broad_themes(requests, cutoff, params)


def build_asks(requests: pd.DataFrame, cutoff, params: Params = PARAMS) -> Themes:
    """v2 unit: one specific ask, i.e. a request plus its near-duplicates.

    Two requests are duplicates when the non-area parts of their titles are
    similar (cosine >= ask_sim) and the full titles are also close
    (cosine >= ask_full_sim, which keeps "filter by tag" in graph view apart
    from "filter by tag" in search). Singletons are asks too: most asks are
    made once.
    """
    cutoff = pd.Timestamp(cutoff)
    if cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize("UTC")
    req = requests[requests["created_at"] < cutoff].reset_index(drop=True)
    if (req["created_at"] >= cutoff).any():
        raise LeakageError("request created after cutoff reached clustering")
    docs = [terms(t, g) for t, g in zip(req["title"], req["tags"])]
    title_docs = [terms(t) for t in req["title"]]
    areas_set = area_terms_of(title_docs, params.area_top_n)
    resid = []
    for d in title_docs:
        r = [t for t in d if t not in areas_set and not any(p in areas_set for p in t.split(" "))]
        resid.append(r if r else d)
    vec = Vectorizer(params.min_df, params.max_features).fit(docs)
    X = vec.transform(docs)
    rvec = Vectorizer(params.min_df, params.max_features).fit(resid)
    R = rvec.transform(resid)
    n = len(req)
    nbrs = []
    for s in range(0, n, 2048):
        S1 = R[s:s + 2048] @ R.T
        S2 = X[s:s + 2048] @ X.T
        ok = (S1 >= params.ask_sim) & (S2 >= params.ask_full_sim)
        for i in range(ok.shape[0]):
            idx = np.nonzero(ok[i])[0]
            nbrs.append(idx[idx != s + i])
    assign = coherent_cluster(nbrs, R, params.ask_sim * params.ask_coherence)
    vocab = vec.terms_of()
    members, cents, kws, labels, areas = [], [], [], [], []
    for c in np.unique(assign):
        idx = np.nonzero(assign == c)[0]
        if len(idx) < params.min_theme_size:
            continue
        cen = X[idx].mean(axis=0)
        nrm = np.linalg.norm(cen)
        if nrm == 0:
            continue
        cen = cen / nrm
        # keywords for the matcher: the ask's own (non-area) terms first
        rc = {}
        for i in idx:
            for t in resid[i]:
                rc[t] = rc.get(t, 0) + 1
        own = [t for t, _ in sorted(rc.items(), key=lambda kv: (-kv[1], -vec.idf[vec.vocab[kv[0]]] if kv[0] in vec.vocab else 0)) if t in vec.vocab]
        kw = own[: params.keyword_top_n]
        if not kw:
            top = np.argsort(-cen)[: params.keyword_top_n]
            kw = [vocab[j] for j in top if cen[j] > 0]
        ac = {}
        for i in idx:
            for t in title_docs[i]:
                if t in areas_set:
                    ac[t] = ac.get(t, 0) + 1
        area = max(ac.items(), key=lambda kv: (kv[1], " " in kv[0]))[0] if ac else ""
        medoid = idx[int(np.argmax(X[idx] @ cen))]
        members.append(idx)
        cents.append(cen)
        kws.append(kw)
        labels.append(req.loc[medoid, "title"])
        areas.append(area)
    C = np.vstack(cents).astype(np.float32) if cents else np.zeros((0, X.shape[1]), np.float32)
    return Themes(cutoff, req, vec, X, members, C, kws, labels, areas, areas_set)


def _build_broad_themes(requests: pd.DataFrame, cutoff, params: Params = PARAMS) -> Themes:
    cutoff = pd.Timestamp(cutoff)
    if cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize("UTC")
    req = requests[requests["created_at"] < cutoff].reset_index(drop=True)
    if (req["created_at"] >= cutoff).any():  # defensive: never let the future in
        raise LeakageError("request created after cutoff reached clustering")
    docs = [terms(t, g) for t, g in zip(req["title"], req["tags"])]
    vec = Vectorizer(params.min_df, params.max_features).fit(docs)
    X = vec.transform(docs)
    assign = greedy_cluster(neighbours(X, params.cluster_sim))
    vocab = vec.terms_of()
    members, cents, kws, labels = [], [], [], []
    for c in np.unique(assign):
        idx = np.nonzero(assign == c)[0]
        if len(idx) < params.min_theme_size:
            continue
        cen = X[idx].mean(axis=0)
        nrm = np.linalg.norm(cen)
        if nrm == 0:
            continue
        cen = cen / nrm
        top = np.argsort(-cen)[: params.keyword_top_n]
        kw = [vocab[j] for j in top if cen[j] > 0]
        medoid = idx[int(np.argmax(X[idx] @ cen))]
        members.append(idx)
        cents.append(cen)
        kws.append(kw)
        labels.append(req.loc[medoid, "title"])
    C = np.vstack(cents).astype(np.float32) if cents else np.zeros((0, X.shape[1]), np.float32)
    return Themes(cutoff, req, vec, X, members, C, kws, labels)
