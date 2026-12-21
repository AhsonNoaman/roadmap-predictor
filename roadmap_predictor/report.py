"""Audit files, scoreboard JSON (for the page) and a Markdown report."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import APP_NAMES, PARAMS, PROCESSED, RESULTS, TUNE_END, Params
from .judge import verified_metrics
from .ledger import RESOLUTIONS, read
from .ledger import verify as verify_ledger


def _scored() -> pd.DataFrame:
    return pd.read_pickle(PROCESSED / "scored_panel.pkl")


def audit(params: Params = PARAMS) -> dict:
    s = _scored()
    H = params.primary_horizon
    test = s[s["cutoff"] >= TUNE_END]
    out = {}
    ob = test[test["app"] == "obsidian"]
    if len(ob):
        with_arch = ob[ob["archived_members"] > 0]
        without = ob[ob["archived_members"] == 0]
        out["obsidian_archive_check"] = {
            "note": "Themes containing at least one topic the forum later moved to 'Feature archive' "
                    "(implemented) vs themes with none. Word-match hit rate in the 180 days after the cutoff.",
            "themes_with_archived_member": int(len(with_arch)),
            "hit_rate_with_archived_member": float(with_arch[f"hit_{H}"].mean()),
            "themes_without": int(len(without)),
            "hit_rate_without": float(without[f"hit_{H}"].mean()),
        }
    tk = []
    for (app, cut), g in test.groupby(["app", "cutoff"]):
        tk.append(g.sort_values("p", ascending=False).head(params.top_k))
    tk = pd.concat(tk)
    sample = tk.sample(min(60, len(tk)), random_state=7)
    sample[["app", "cutoff", "label", "keywords", "size", "p", f"hit_{H}", "match_score_{0}".format(H),
            "match_text", "match_date"]].to_csv(RESULTS / "audit_sample.csv", index=False)
    out["audit_sample_rows"] = int(len(sample))
    with open(RESULTS / "audit.json", "w") as fh:
        json.dump(out, fh, indent=2)
    return out


def scoreboard(params: Params = PARAMS) -> dict:
    with open(RESULTS / "backtest_summary.json") as fh:
        summary = json.load(fh)
    s = _scored()
    H = params.primary_horizon
    k = params.top_k
    test = s[s["cutoff"] >= TUNE_END]
    verified = verified_metrics(s, params)

    apps = {}
    for app in ["pooled"] + sorted(test["app"].unique()):
        r = summary[f"h{H}"]["test"][app]
        r90 = summary["h90"]["test"][app]
        apps[app] = {
            "name": APP_NAMES.get(app, "All three apps"),
            "cutoffs": r["cutoffs"],
            "predictions": r["predictions_scored"],
            "word_match": {
                "model_hit_rate": round(r[f"precision_at_{k}_model"], 3),
                "model_hit_rate_ci95": [round(x, 3) for x in r["precision_ci95_model"]],
                "most_requested_hit_rate": round(r[f"precision_at_{k}_most_requested_all_time"], 3),
                "most_requested_90d_hit_rate": round(r[f"precision_at_{k}_most_requested_90d"], 3),
                "team_recent_work_hit_rate": round(r[f"precision_at_{k}_team_recent_work"], 3),
                "random_hit_rate": round(r[f"precision_at_{k}_random"], 3),
                "base_rate": round(r["base_rate"], 3),
                "auc": round(r["auc_model"], 3),
                "brier": round(r["brier_model"], 4),
                "brier_constant": round(r["brier_base_rate_constant"], 4),
                "model_hit_rate_90d": round(r90[f"precision_at_{k}_model"], 3),
                "base_rate_90d": round(r90["base_rate"], 3),
            },
            "verified": verified.get(app) if verified else None,
        }

    timeline = []
    for (app, cut), g in test.groupby(["app", "cutoff"]):
        top = g.sort_values("p", ascending=False).head(k)
        timeline.append({"app": app, "cutoff": cut, "hits": int(top[f"hit_{H}"].sum()), "of": int(len(top)),
                         "base_rate": round(float(g[f"hit_{H}"].mean()), 3)})

    examples = verified_examples()
    cal = pd.read_csv(RESULTS / "calibration.csv").round(3).to_dict("records")
    ledger = read()
    res = {r["prediction_id"]: r for r in read(RESOLUTIONS)}
    live = [{"claim": r["claim"], "app": r["app"], "made": r["as_of"], "deadline": r["deadline"],
             "p": r["probability"], "requests": r["requests_total"],
             "examples": r["example_requests"][:2],
             "status": res.get(r["id"], {}).get("outcome", "open"), "sha256": r["sha256"][:12]}
            for r in ledger]
    ok, msg = verify_ledger()
    board = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "horizon_days": H, "top_k": k, "held_out_from": TUNE_END,
        "apps": apps, "timeline": timeline, "calibration": cal, "examples": examples,
        "live": live, "ledger_check": msg if ok else f"FAILED: {msg}",
        "coefficients_last": summary[f"h{H}"].get("coefficients_last"),
    }
    with open(RESULTS / "scoreboard.json", "w") as fh:
        json.dump(board, fh, indent=1, default=float)
    _markdown(board)
    return board


def verified_examples(limit_per_app: int = 40) -> list:
    """Model top-10 picks from the held-out period with the blind judge's verdict
    and the release-note line it pointed to (results/judged_items.jsonl)."""
    path = RESULTS / "judged_items.jsonl"
    if not os.path.exists(path):
        return []
    rows = [json.loads(l) for l in open(path)]
    out = []
    for r in rows:
        if r["period"] != "test" or "model" not in r["picked_by"].split(","):
            continue
        cand = next((c for c in r["candidates"] if c["cid"] == r.get("cid")), None)
        out.append({
            "app": r["app"], "cutoff": r["cutoff"], "deadline": r["window_end"],
            "ask": r["request_titles"][0], "similar_requests": r["n_requests"],
            "verdict": r["verdict"], "reason": r.get("reason"),
            "shipped": cand["text"] if cand else None, "shipped_on": cand["date"] if cand else None,
            "source": cand["url"] if cand else None,
        })
    out.sort(key=lambda e: (e["app"], e["cutoff"]))
    return out


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.0f}%"


def _markdown(b: dict) -> None:
    L = ["# roadmap-predictor results", "",
         f"Held-out period: cutoffs from {b['held_out_from']}; horizon {b['horizon_days']} days; top {b['top_k']} per app per quarter.", ""]
    L += ["## Word-match labels (all themes, automatic)", "",
          "| app | model top-10 hit rate | most-requested | team's recent work | random | AUC |",
          "|---|---|---|---|---|---|"]
    for a, r in b["apps"].items():
        w = r["word_match"]
        L.append(f"| {r['name']} | {_pct(w['model_hit_rate'])} | {_pct(w['most_requested_hit_rate'])} | "
                 f"{_pct(w['team_recent_work_hit_rate'])} | {_pct(w['random_hit_rate'])} | {w['auc']:.2f} |")
    if any(r.get("verified") for r in b["apps"].values()):
        L += ["", "## Blind-judged outcomes (the headline)", "",
              "Share of picks where the team shipped the ask or part of it within 180 days (exact ask in brackets).", "",
              "| app | model | most-requested | last 90 days | team's recent work | random request |",
              "|---|---|---|---|---|---|"]
        for a, r in b["apps"].items():
            v = r.get("verified")
            if not v:
                continue
            def c(key):
                x = v.get(key)
                return "n/a" if not x else f"{_pct(x['shipped_or_partial_rate'])} ({_pct(x['shipped_rate'])})"
            L.append(f"| {r['name']} | {c('model')} | {c('most_requested_all_time')} | {c('most_requested_90d')} | "
                     f"{c('team_recent_work')} | {c('random_sample')} |")
    L += ["", "## Live predictions", ""]
    if b["live"]:
        for r in b["live"]:
            L.append(f"- {r['claim']} (p={r['p']}, {r['status']}, hash {r['sha256']})")
    else:
        L.append("None yet.")
    with open(RESULTS / "REPORT.md", "w") as fh:
        fh.write("\n".join(L) + "\n")
