"""Write the three small files the scoreboard page reads (results/scoreboard/*.json).

Each file is {"rows": [...], "meta": [...]}; meta carries this script's own
text so a reader of the page can see exactly how the rows were made.
"""
from __future__ import annotations

import json
import os

from .config import APP_NAMES, RESULTS
from .ledger import RESOLUTIONS, read

OUT = RESULTS / "scoreboard"
METHODS = [("model", "This model"), ("most_requested_90d", "Most requested, last 90 days"),
           ("team_recent_work", "Closest to the team's recent work"),
           ("most_requested_all_time", "Most requested, all time"), ("random_sample", "A random request")]


def _meta(inputs: str) -> list:
    with open(__file__) as fh:
        code = fh.read()
    return [{"label": "export_scoreboard.py", "value": code, "type": "code", "lang": "python"},
            {"label": "Input", "value": inputs}]


def run() -> dict:
    os.makedirs(OUT, exist_ok=True)
    with open(RESULTS / "scoreboard.json") as fh:
        board = json.load(fh)
    rows = []
    for app, r in board["apps"].items():
        v = r.get("verified") or {}
        for key, label in METHODS:
            x = v.get(key)
            if not x:
                continue
            rows.append({"app": APP_NAMES.get(app, "All three apps"), "method": label,
                         "picks": x["n"],
                         "progress_pct": round(100 * x["shipped_or_partial_rate"], 1),
                         "ci_low_pct": round(100 * x["shipped_or_partial_ci95"][0], 1),
                         "ci_high_pct": round(100 * x["shipped_or_partial_ci95"][1], 1),
                         "exact_pct": round(100 * x["shipped_rate"], 1)})
    _write("verified", rows, "results/scoreboard.json (blind-judged held-out outcomes)")

    picks = []
    for i, e in enumerate(board["examples"]):
        picks.append({"pick_id": f"p{i + 1:03d}", "app": APP_NAMES[e["app"]], "predicted_on": e["cutoff"], "deadline": e["deadline"],
                      "ask": e["ask"], "similar_requests": e["similar_requests"],
                      "verdict": {"shipped": "Shipped", "partial": "In part", "not_shipped": "Not shipped"}[e["verdict"]],
                      "what_shipped": e["shipped"] or "", "shipped_on": e["shipped_on"] or "",
                      "judge_reason": e["reason"] or ""})
    _write("picks", picks, "results/judged_items.jsonl (model's top 10 per app per quarter, 2023-26)")

    res = {r["prediction_id"]: r for r in read(RESOLUTIONS)}
    live = []
    for r in read():
        live.append({"app": APP_NAMES[r["app"]], "ask": r["theme_name"], "made_on": r["as_of"],
                     "deadline": r["deadline"], "probability_pct": round(100 * r["probability"]),
                     "exact_pct": round(100 * r["probability_exact_ask"]),
                     "requests": r["requests_total"],
                     "status": res.get(r["id"], {}).get("outcome", "open"), "hash": r["sha256"][:12]})
    _write("live", live, "predictions/ledger.jsonl (hash-chained)")
    return {"verified": len(rows), "picks": len(picks), "live": len(live)}


def _write(name: str, rows: list, inputs: str) -> None:
    with open(OUT / f"{name}.json", "w") as fh:
        json.dump({"rows": rows, "meta": _meta(inputs)}, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    print(run())
