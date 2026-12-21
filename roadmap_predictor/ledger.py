"""Append-only prediction ledger for live mode.

Every live prediction is written once to predictions/ledger.jsonl with a
SHA-256 hash that covers the record and the previous record's hash (a hash
chain). Editing or deleting any past prediction breaks every hash after it,
so the track record can be checked by anyone with `verify`.

Outcomes are never written back into the ledger. `score` appends a separate
record per resolved prediction to predictions/resolutions.jsonl.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import PARAMS, PREDICTIONS, Params
from .text import Vectorizer, terms

LEDGER = PREDICTIONS / "ledger.jsonl"
RESOLUTIONS = PREDICTIONS / "resolutions.jsonl"
VECTORS = PREDICTIONS / "vectorizers"


def _canon(rec: dict) -> str:
    return json.dumps({k: v for k, v in rec.items() if k != "sha256"}, sort_keys=True, ensure_ascii=False)


def record_hash(rec: dict) -> str:
    return hashlib.sha256(_canon(rec).encode("utf-8")).hexdigest()


def read(path=LEDGER) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def append(records: list[dict], path=LEDGER) -> list[dict]:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    prev = read(path)
    prev_hash = prev[-1]["sha256"] if prev else "0" * 64
    out = []
    with open(path, "a", encoding="utf-8") as fh:
        for r in records:
            r = dict(r)
            r["prev_sha256"] = prev_hash
            r["sha256"] = record_hash(r)
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
            prev_hash = r["sha256"]
            out.append(r)
    return out


def verify(path=LEDGER) -> tuple[bool, str]:
    prev_hash = "0" * 64
    for i, r in enumerate(read(path)):
        if r.get("prev_sha256") != prev_hash:
            return False, f"record {i} ({r.get('id')}): chain broken"
        if record_hash(r) != r.get("sha256"):
            return False, f"record {i} ({r.get('id')}): content changed after it was written"
        prev_hash = r["sha256"]
    return True, "ok"


def save_vectorizer(vec: Vectorizer, app: str, as_of: str) -> str:
    os.makedirs(VECTORS, exist_ok=True)
    path = VECTORS / f"{app}_{as_of}.json"
    with open(path, "w") as fh:
        json.dump({"vocab": vec.vocab, "idf": vec.idf.tolist(), "min_df": vec.min_df}, fh)
    return str(path.relative_to(PREDICTIONS.parent))


def load_vectorizer(path: str) -> Vectorizer:
    with open(PREDICTIONS.parent / path) as fh:
        d = json.load(fh)
    v = Vectorizer(d.get("min_df", 2))
    v.vocab = {k: int(i) for k, i in d["vocab"].items()}
    v.idf = np.array(d["idf"], dtype=np.float32)
    return v


def score(releases_by_app: dict, today: str | None = None, params: Params = PARAMS) -> list[dict]:
    """Resolve predictions whose deadline has passed. Appends to resolutions.jsonl."""
    today = pd.Timestamp(today or datetime.now(timezone.utc).date().isoformat(), tz="UTC")
    done = {r["prediction_id"] for r in read(RESOLUTIONS)}
    new = []
    for rec in read(LEDGER):
        if rec["id"] in done:
            continue
        deadline = pd.Timestamp(rec["deadline"], tz="UTC")
        if deadline > today or rec["app"] not in releases_by_app:
            continue
        rel = releases_by_app[rec["app"]]
        start = pd.Timestamp(rec["as_of"], tz="UTC")
        win = rel[(rel["date"] > start) & (rel["date"] <= deadline) & (~rel["is_bugfix"]) & (~rel["is_heading_like"])]
        win = win.reset_index(drop=True)
        vec = load_vectorizer(rec["vectorizer"])
        cen = np.zeros(len(vec.vocab), np.float32)
        for t, w in rec["centroid"].items():
            if t in vec.vocab:
                cen[vec.vocab[t]] = w
        best, best_j = 0.0, None
        if len(win):
            bt = [terms(t) for t in win["text"]]
            B = vec.transform(bt)
            sims = B @ cen
            kws = {k for k in rec["keywords"] if k in vec.vocab and vec.idf[vec.vocab[k]] >= params.keyword_min_idf}
            for j, s in enumerate(sims):
                if kws & set(bt[j]) and s > best:
                    best, best_j = float(s), j
        hit = best >= params.match_sim
        new.append({
            "prediction_id": rec["id"], "resolved_at": today.date().isoformat(),
            "outcome": "hit" if hit else "miss", "method": "word-match",
            "match_score": round(best, 4),
            "evidence": (win.loc[best_j, "text"] if hit else ""),
            "evidence_date": (str(win.loc[best_j, "date"])[:10] if hit else ""),
            "evidence_url": (win.loc[best_j, "url"] if hit else ""),
        })
    if new:
        os.makedirs(PREDICTIONS, exist_ok=True)
        with open(RESOLUTIONS, "a", encoding="utf-8") as fh:
            for r in new:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return new
