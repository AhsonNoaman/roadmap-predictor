# roadmap-predictor

Predicts what an app will ship next from what its users keep asking for, then checks itself against what actually shipped.

## Who it's for

Product managers and strategy teams who track competitors. Today that's mostly gut feel ("their forum is loud about X, they'll probably build it"). This turns it into dated, checkable predictions with a public track record.

## What it does

1. Reads an app's public feature-request forum and groups duplicate requests into specific asks ("Add support for passkeys", not "security").
2. Every quarter, ranks the open asks by how likely the team is to ship them in the next 180 days, using only what was public on that date: how many people asked, how recently, and how close the ask is to what the team just shipped.
3. Writes the top picks as dated claims to an append-only, hash-chained ledger.
4. When a deadline passes, checks the app's release notes and scores each claim as a hit or a miss.

## What I found

Across 14 held-out quarters (2023 to 2026) for Obsidian, Bitwarden and Home Assistant, 38 app-quarters in all, **the model's top picks saw the ask ship, fully or in part, within 6 months 21% of the time, about twice the rate of simply picking the most-requested asks (10%) and four times a random request (5%).** Every outcome was checked by a blind judge that never saw which method picked it.

| Picks (top 10 per app per quarter) | Shipped in full or in part | Shipped in full |
|---|---|---|
| This model | 21% (17 to 25%) | 2.6% |
| Most requested of all time | 10% | 0.5% |
| Most requested in the last 90 days | 16% | 3.4% |
| Closest to what the team just shipped | 16% | 2.9% |
| A random request | 5% | 0.5% |

Two things stood out:

- **Volume alone is a weak signal.** Of the four ways to rank, picking the all-time most-requested asks did worst. The best predictors were recent demand plus closeness to what the team was already building.
- **Teams rarely ship exactly what the forum asked for.** Fewer than 3 in 100 top picks shipped as asked within 6 months. Forums tell you where a team will invest, not the exact feature.

## How it was tested

- **No look-ahead.** At each date the model only sees requests posted before it and release notes published before it. Vote and view counts are never used, because forums only show today's totals. Forum titles edited after a launch ("✅ Passkeys", "[SOLVED]") are cleaned first.
- **Frozen before the test.** Thresholds were tuned on 2021 to 2022 and frozen; 2023 to 2026 was never used for tuning.
- **Blind judging.** Word overlap between a request and a release note overstates hits (it scored 50% for the same picks). So every pick, plus a random sample for the baseline, went to a judge that saw only the request titles and the release notes from that window. 6,769 judgments in total.
- **What didn't work** is written up too: broad topic clusters (v1) gave claims too vague to act on, and a model trained on judged labels (v3) did worse. See [docs/method.md](docs/method.md).

## Live predictions

On Dec 21, 2026 it made 20 predictions for Obsidian and Bitwarden, due Jun 19, 2027, in [predictions/ledger.jsonl](predictions/ledger.jsonl). Each record carries the hash of the one before it, so a prediction can't be edited after the fact without breaking the chain (`roadmap-predictor verify`).

## Run it

The raw collected forum pages aren't in the repo (see [docs/data.md](docs/data.md)); collect them first with `python -m roadmap_predictor.collect`.

```
pip install -e ".[dev]"
make all          # build data, backtest, report (about 5 minutes)
roadmap-predictor predict --as-of 2026-12-21
roadmap-predictor score   # after deadlines pass
make test
```

Python 3.10+, numpy and pandas only.

## Links

- Method, leakage rules and negative results: [docs/method.md](docs/method.md)
- Data sources and how they were collected: [docs/data.md](docs/data.md)
- Full results: [results/REPORT.md](results/REPORT.md), every judged outcome: `results/judged_items.jsonl`
