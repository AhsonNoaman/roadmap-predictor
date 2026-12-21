# Method

## The question

At a date T, given only what was public at T, which user requests will an app's team ship in the next 180 days?

## Data at T

- **Requests:** every feature-request topic created before T on the app's public forum: creation time, title and tags. Status tags ("released", "implemented") and Obsidian's "Feature archive" membership are kept only as evaluation labels.
- **Release notes:** every changelog line published before T.
- **Never used:** votes, replies and views. Forums show today's totals, which include votes cast after T, often after the feature shipped.
- **Edited titles:** moderators edit titles after a launch ("✅ Passkeys", "[SOLVED] ...", "IMPLEMENTED: ..."). These markers are stripped before anything sees a title (`load.strip_status`). This was found partway through the project; 273 judgments were redone because of it (kept in `data/labels/superseded/`).

## From requests to asks

Short titles are dominated by their product area ("graph view", "publish", "passkeys"), so plain TF-IDF clustering lumps every graph-view request together. For each T:

1. The 60 most common terms in titles before T are treated as **area** terms.
2. Two requests are duplicates when the non-area parts of their titles are similar (cosine >= 0.5) and the full titles are also close (cosine >= 0.3).
3. A greedy clustering groups duplicates; a request joins a group only if it is close, on average, to every member already there. This stops short titles from becoming hubs.
4. Every group, including single requests, is an **ask**. Its name is its most central title.

## Features at T (`features.py`)

Requests in the last 90, 180 and 365 days and in total; momentum (last 180 days vs the 180 before); age; days since the last request; closeness to release notes from the 180 days before T (max similarity, count of close lines, whether one already matches); how much the team shipped in the ask's area lately; how many distinct words the ask has.

## Model (`backtest.py`, `model.py`)

L2 logistic regression, walk-forward and pooled across apps. At T it trains only on (ask, cutoff) rows whose 180-day window had closed by T. Training labels are automatic word-match labels: did a non-bug-fix release line in (T, T+180d] share the ask's distinctive words and pass a similarity threshold. Before enough rows exist (all inside the tuning period) a transparent heuristic ranks instead.

## Evaluation

- **Cutoffs:** quarterly. Tuning period: cutoffs before 2023-01-01 (thresholds chosen there and frozen in `config.py`). Test period: 2023-01-01 to 2026-04-01 (Home Assistant to 2025-04-01, because its forum stopped taking requests in June 2025).
- **Picks:** top 10 per app per quarter, for the model and three baselines: most requested of all time, most requested in the last 90 days, and closest to what the team just shipped. Plus 20 random asks per cutoff for the base rate.
- **Why a judge:** word-match labels overstate hits. On the same picks they score the model at 50%; hand checks showed most of those were "same area", not "same ask".
- **Judging:** each item shows the ask's titles (first = the ask, the rest = duplicates) and the 10 release lines from (T, T+180d] most similar to it. The judge answers shipped, partial (a clearly related smaller part, or one of the duplicate titles) or not shipped, and is told to use only the text shown. It never sees which method picked the item, the model's score or any other item. Instructions: `results/judge_queue/INSTRUCTIONS.md`. Every judged item, with its verdict and reason, is in `results/judged_items.jsonl`.
- **Judges:** Claude subagents, reading each item. A language model's training data could in principle hint at what shipped, which is why the judge only answers "does one of these lines deliver this ask" and why no language model is used anywhere in the predictor itself.

## Results (held-out, blind-judged)

| Picks | n | Shipped in full or in part (95% CI) | Shipped in full |
|---|---|---|---|
| Model | 380 | 20.5% (16.6 to 24.7) | 2.6% |
| Most requested, all time | 380 | 10.0% (7.1 to 13.2) | 0.5% |
| Most requested, last 90 days | 380 | 16.1% (12.6 to 20.0) | 3.4% |
| Team's recent work | 380 | 16.1% (12.4 to 19.7) | 2.9% |
| Random ask | 760 | 5.3% (3.8 to 7.0) | 0.5% |

By app (model vs most-requested vs random, shipped in full or in part): Obsidian 18% vs 4% vs 2%; Bitwarden 19% vs 11% vs 6%; Home Assistant 27% vs 17% vs 8%.

## What didn't work

- **v1, broad themes.** TF-IDF clusters at the topic level (median 24 requests each, e.g. everything about "web vault"). Judged hit rates came out about the same as v2 (22.6% in full or in part, 2.9% in full, n=380), but the claims were too vague to act on: "something in this bundle of 24 requests ships" is easy to satisfy and hard to act on, and a random v1 theme already scored 7.5%. v2 makes one specific claim per ask at a similar hit rate and a lower random baseline. Kept in `results/v1/`.
- **v3, learning from judged labels.** 1,642 judged outcomes from cutoffs up to 2022-07-01 (40 random asks plus each method's top 15 per cutoff), L2 chosen by leave-one-cutoff-out CV, frozen, then scored on the test period: 15.5%, below the walk-forward model's 20.5%. In-sample CV AUC was only 0.61. Many noisy labels beat a few clean ones here. `results/model_v3.json`.

## Live claims

`predict` runs the same model and top-10 rule at a date and writes claims to `predictions/ledger.jsonl`. The stated probability is calibrated to the judged backtest outcomes (`results/calibration_verified.json`): "ships at least part of this ask by the deadline", with the probability of the exact ask alongside. Each record includes the request ids behind it and the previous record's SHA-256, so the chain breaks if anything is edited.

## Limits

- Matching and retrieval are lexical (no embeddings were available offline). If a release note describes an ask in completely different words, retrieval can miss it, and the judge then says not shipped. This affects every method equally.
- Bitwarden's release notes are summaries (531 lines for 2020 to 2026), and most dates are estimated from version numbers (2023.5.0 becomes May 15, 2023).
- About 12% of Obsidian release lines were cut at about 120 characters during collection.
- Topics deleted from a forum, or moved to Obsidian's "Basement", are missing (survivorship).
- Judges are consistent but not perfect; "partial" calls on vague asks ("Improve the live preview") are the softest.
