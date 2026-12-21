"""Command line: python -m roadmap_predictor.cli <command>

  build-data           raw files -> data/processed/*.csv
  tune                 threshold search on the tuning period -> results/tuning.json
  backtest             walk-forward backtest -> results/*
  judge-queue          export the blind-judge queue for the held-out evaluation set
  judge                judge queued items with the Anthropic API (needs ANTHROPIC_API_KEY)
  predict --as-of D    live predictions as of date D (add --write to append to the ledger)
  score [--today D]    resolve ledger predictions whose deadline has passed
  learn                v3: fit the model on blind-judged outcomes (training cutoffs only)
  verify               check the ledger's hash chain
  report               audit files, results/scoreboard.json and results/REPORT.md
"""
from __future__ import annotations

import argparse
import json
import sys

from .config import APPS


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="roadmap-predictor")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-data")
    sub.add_parser("tune")
    sub.add_parser("backtest")
    jq = sub.add_parser("judge-queue")
    jq.add_argument("--period", default="test", choices=["test", "train"])
    jq.add_argument("--random", type=int, default=20)
    jq.add_argument("--top-k", type=int)
    jq.add_argument("--prefix", default="queue")
    j = sub.add_parser("judge")
    j.add_argument("--model")
    j.add_argument("--max-items", type=int)
    p = sub.add_parser("predict")
    p.add_argument("--as-of", required=True)
    p.add_argument("--app", choices=APPS, action="append")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--write", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--today")
    sub.add_parser("verify")
    sub.add_parser("learn")
    sub.add_parser("report")
    a = ap.parse_args(argv)

    if a.cmd == "build-data":
        from .load import build_all
        print(json.dumps(build_all(), indent=2))
    elif a.cmd == "tune":
        from .tune import run
        print(json.dumps(run(), indent=2))
    elif a.cmd == "backtest":
        from .backtest import run
        s = run()
        print(json.dumps(s["h180"]["test"]["pooled"], indent=2, default=str))
    elif a.cmd == "judge-queue":
        import pandas as pd
        from .config import PROCESSED
        from .judge import build_queue
        print(build_queue(pd.read_pickle(PROCESSED / "scored_panel.pkl"), period=a.period,
                          random_n=a.random, top_k=a.top_k, prefix=a.prefix), "items queued")
    elif a.cmd == "judge":
        from .judge import judge_with_api
        print(judge_with_api(a.model, a.max_items), "items judged")
    elif a.cmd == "predict":
        from .predict import predict
        for app in a.app or ["obsidian", "bitwarden"]:
            df = predict(app, a.as_of, k=a.k, write=a.write)
            for _, r in df.iterrows():
                print(f"{r['p_progress']:.2f} / exact {r['p_exact']:.2f}  {r['claim']}  ({int(r['n_total'])} requests)")
    elif a.cmd == "score":
        from .ledger import score
        from .load import read_processed
        rel = {app: read_processed(app)[1] for app in APPS}
        print(json.dumps(score(rel, a.today), indent=2))
    elif a.cmd == "learn":
        from .learn import fit, fit_verified_calibration
        print(json.dumps(fit(), indent=2))
        print(json.dumps(fit_verified_calibration(), indent=2))
    elif a.cmd == "verify":
        from .ledger import verify
        ok, msg = verify()
        print(msg)
        return 0 if ok else 1
    elif a.cmd == "report":
        from .report import audit, scoreboard
        print(json.dumps(audit(), indent=2))
        b = scoreboard()
        print(json.dumps(b["apps"]["pooled"], indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
