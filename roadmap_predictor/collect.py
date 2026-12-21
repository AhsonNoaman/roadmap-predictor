"""Collect a Discourse forum's feature-request list (public JSON).

    python -m roadmap_predictor.collect forum.obsidian.md feature-requests/8 data/raw/obsidian/fr_pages

Writes one TSV per page (id, created_at, title, tags), the same format the
backtest reads. It checks robots.txt first, sends one request at a time with a
pause between them, and stops at the first empty page. Nothing is sent but a
plain GET with a generic user agent.

Release notes differ by site, so they are not scraped here: see docs/data.md
for how each changelog was collected and the JSON Lines format load.py reads.
"""
from __future__ import annotations

import os
import sys
import time
import urllib.robotparser

UA = "roadmap-predictor/0.1 (research; public pages only)"


def parse_topic_list(payload: dict) -> list[dict]:
    """Discourse /c/<slug>/<id>.json -> rows. Only fields known at creation time are kept;
    vote, reply and view counts are dropped on purpose (they are today's totals)."""
    out = []
    for t in payload.get("topic_list", {}).get("topics", []):
        tags = t.get("tags") or []
        tags = [x["name"] if isinstance(x, dict) else str(x) for x in tags]
        out.append({"id": int(t["id"]), "created_at": t["created_at"],
                    "title": " ".join(str(t.get("title", "")).split()), "tags": ",".join(tags)})
    return out


def to_tsv(rows: list[dict]) -> str:
    return "".join(f"{r['id']}\t{r['created_at']}\t{r['title']}\t{r['tags']}\n" for r in rows)


def allowed(host: str, path: str) -> bool:
    rp = urllib.robotparser.RobotFileParser()
    rp.set_url(f"https://{host}/robots.txt")
    rp.read()
    return rp.can_fetch(UA, f"https://{host}{path}")


def collect(host: str, category: str, out_dir: str, start: int = 0, pause: float = 2.0,
            max_pages: int = 1000) -> int:
    import requests  # optional dependency, only needed to collect

    path = f"/c/{category}.json"
    if not allowed(host, path):
        raise SystemExit(f"robots.txt disallows {path} on {host}")
    os.makedirs(out_dir, exist_ok=True)
    total = 0
    for page in range(start, start + max_pages):
        r = requests.get(f"https://{host}{path}", params={"order": "created", "page": page},
                         headers={"User-Agent": UA}, timeout=30)
        if r.status_code == 429:
            time.sleep(60)
            r = requests.get(f"https://{host}{path}", params={"order": "created", "page": page},
                             headers={"User-Agent": UA}, timeout=30)
        r.raise_for_status()
        rows = parse_topic_list(r.json())
        if not rows:
            break
        with open(os.path.join(out_dir, f"page_{page:04d}.tsv"), "w") as fh:
            fh.write(to_tsv(rows))
        total += len(rows)
        time.sleep(pause)
    return total


if __name__ == "__main__":
    host, category, out = sys.argv[1:4]
    print(collect(host, category, out), "topics")
