"""Load raw collected data into tidy tables.

Raw layout (data/raw/<app>/):
  fr_pages/page_NNNN.tsv       one forum topic per line: id, created_at, title, tags
  archive_pages/page_NNNN.tsv  (Obsidian only) topics moved to "Feature archive" = implemented
  changelog/*.jsonl            one release-note bullet per line

Only a topic's creation time, title and non-status tags are used as model
inputs. Status tags and archive membership are kept as evaluation labels.
"""
from __future__ import annotations

import glob
import json
import os
import re

import pandas as pd

from .config import APPS, BUGFIX_SECTIONS, PROCESSED, RAW, STATUS_TAGS

META_TITLE = re.compile(
    r"^(about the .* category|heads-up: feature requests are moving|welcome to|read this before)",
    re.I,
)



# Moderators and authors edit titles after a feature ships ("✅ Passkeys",
# "[SOLVED] ...", "IMPLEMENTED: ..."). Today's title would leak the outcome,
# so status markers are stripped before anything (model or judge) sees a title.
# The original is kept in title_raw for the audit trail.
_STATUS_WORDS = r"(?:already\s+)?(?:implemented|solved|done|shipped|completed|released|resolved|fixed)"
_STATUS_PATTERNS = [
    re.compile(r"[\u2705\u2714\u2611\u2713\u2611\ufe0f]"),
    re.compile(r"[\[\(]\s*" + _STATUS_WORDS + r"[^\]\)]{0,20}[\]\)]", re.I),
    re.compile(r"^\s*" + _STATUS_WORDS + r"\s*[:\-–]\s*", re.I),
    re.compile(r"\s*[\-–]\s*" + _STATUS_WORDS + r"\s*$", re.I),
]


def strip_status(title: str) -> str:
    t = title or ""
    for p in _STATUS_PATTERNS:
        t = p.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip(" -–:")

def _read_pages(folder: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, "page_*.tsv"))):
        page = int(re.findall(r"\d+", os.path.basename(path))[0])
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                parts = line.split("\t")
                if len(parts) < 3:
                    continue
                tid, created, title = parts[0].strip(), parts[1].strip(), parts[2].strip()
                tags = parts[3].strip() if len(parts) > 3 else ""
                if not tid.isdigit() or not created[:4].isdigit():
                    continue
                rows.append({"id": int(tid), "created_at": created, "title": strip_status(title),
                             "title_raw": title,
                             "tags_raw": tags, "page": page})
    return rows


def split_tags(tags_raw: str) -> tuple[list[str], list[str]]:
    """Return (feature_tags, status_tags). Faceted tags like 'os:mac' are dropped."""
    feat, status = [], []
    for t in (tags_raw or "").split(","):
        t = t.strip().lower()
        if not t:
            continue
        if t in STATUS_TAGS:
            status.append(t)
        elif ":" in t:
            continue
        else:
            feat.append(t)
    return feat, status


def load_requests(app: str, raw: str | os.PathLike = RAW) -> pd.DataFrame:
    base = os.path.join(raw, app)
    rows = [dict(r, source="forum") for r in _read_pages(os.path.join(base, "fr_pages"))]
    rows += [dict(r, source="archive") for r in _read_pages(os.path.join(base, "archive_pages"))]
    cols = ["app", "id", "created_at", "title", "title_raw", "tags", "status_tags", "archived", "source"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce", format="ISO8601")
    df = df.dropna(subset=["created_at"])
    df = df[~df["title"].str.match(META_TITLE)]
    # A topic can appear twice (page boundaries shift while paging). An archive
    # copy wins, because it carries the implemented label.
    df["archived"] = df["source"].eq("archive")
    df = df.sort_values(["id", "archived"], ascending=[True, False]).drop_duplicates("id")
    split = df["tags_raw"].map(split_tags)
    df["tags"] = split.map(lambda x: ",".join(x[0]))
    df["status_tags"] = split.map(lambda x: ",".join(x[1]))
    df["app"] = app
    df = df.sort_values("created_at").reset_index(drop=True)
    return df[cols]


def load_releases(app: str, raw: str | os.PathLike = RAW) -> pd.DataFrame:
    rows = []
    for path in sorted(glob.glob(os.path.join(raw, app, "changelog", "*.jsonl"))):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = (d.get("text") or "").strip()
                if not text or not d.get("date"):
                    continue
                rows.append({
                    "app": app,
                    "version": str(d.get("version", "")),
                    "date": d["date"][:10],
                    "date_approx": bool(d.get("date_approx", False)),
                    "platform": d.get("platform", ""),
                    "section": d.get("section", "") or "",
                    "text": text,
                    "url": d.get("url", ""),
                })
    cols = ["app", "version", "date", "date_approx", "platform", "section", "text", "url", "is_bugfix",
            "is_heading_like"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.dropna(subset=["date"])
    df["is_bugfix"] = df["section"].str.strip().str.lower().isin(BUGFIX_SECTIONS) | \
        df["text"].str.match(r"^(fixed|fix(es)?|bug ?fix)\b", case=False)
    # Very short lines are usually sub-headings captured as bullets ("Main
    # settings", "Hotkeys"), except Home Assistant's integration names and
    # feature headings, which are short by design.
    short = df["text"].str.split().str.len() <= 3
    named = df["section"].isin(["new_integration", "ui_config", "feature"])
    df["is_heading_like"] = short & ~named
    df = df.drop_duplicates(["date", "platform", "text"]).sort_values("date").reset_index(drop=True)
    return df[cols]


def build_all(raw=RAW, out=PROCESSED) -> dict:
    os.makedirs(out, exist_ok=True)
    summary = {}
    for app in APPS:
        req = load_requests(app, raw)
        rel = load_releases(app, raw)
        req.to_csv(os.path.join(out, f"{app}_requests.csv"), index=False)
        rel.to_csv(os.path.join(out, f"{app}_releases.csv"), index=False)
        summary[app] = {
            "requests": int(len(req)),
            "requests_archived": int(req["archived"].sum()) if len(req) else 0,
            "requests_from": str(req["created_at"].min())[:10] if len(req) else None,
            "requests_to": str(req["created_at"].max())[:10] if len(req) else None,
            "release_bullets": int(len(rel)),
            "release_bullets_non_bugfix": int((~rel["is_bugfix"]).sum()) if len(rel) else 0,
            "releases_from": str(rel["date"].min())[:10] if len(rel) else None,
            "releases_to": str(rel["date"].max())[:10] if len(rel) else None,
        }
    return summary


def read_processed(app: str, out=PROCESSED) -> tuple[pd.DataFrame, pd.DataFrame]:
    req = pd.read_csv(os.path.join(out, f"{app}_requests.csv"), keep_default_na=False)
    rel = pd.read_csv(os.path.join(out, f"{app}_releases.csv"), keep_default_na=False)
    req["created_at"] = pd.to_datetime(req["created_at"], utc=True, format="ISO8601")
    rel["date"] = pd.to_datetime(rel["date"], utc=True, format="ISO8601")
    req["archived"] = req["archived"].astype(str).str.lower().eq("true")
    rel["is_bugfix"] = rel["is_bugfix"].astype(str).str.lower().eq("true")
    rel["is_heading_like"] = rel["is_heading_like"].astype(str).str.lower().eq("true")
    return req, rel
