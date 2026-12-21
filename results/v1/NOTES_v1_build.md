# Notes for the README (from the build session)

## Pipeline (what each stage does)
1. `build-data`: raw forum topic lists + changelog JSONL -> `data/processed/*.csv`.
   Inputs kept per topic: created_at, title, non-status tags. Status tags
   (released, implemented, ...) and Obsidian "Feature archive" membership are
   kept only as evaluation labels. Changelog bullets are flagged as bug fixes
   (section "No longer broken"/"Fixed"/...; text starting "Fixed") and as
   heading-like (<=3 words, except Home Assistant integration names/features).
2. `tune` (tuning period only, cutoffs before 2023-01-01) -> `results/tuning.json`.
3. `backtest`: quarterly cutoffs. Per cutoff: cluster requests created before T
   (TF-IDF + greedy density clustering), compute leakage-free features, label
   each theme by word-match against non-bug-fix release notes in (T, T+H].
   Model = L2 logistic regression, walk-forward and pooled across apps: at T it
   trains only on rows whose 180-day window closed by T. Baselines use the same
   themes and labels.
4. `judge-queue` / `judge`: blind verification of the held-out evaluation set
   (see "Why a judge" below).
5. `predict --as-of D [--write]` live claims into a hash-chained ledger;
   `score` resolves due claims; `verify` checks the chain.
6. `report`: `results/scoreboard.json` (for the page), `results/REPORT.md`,
   `results/audit.json`, `results/audit_sample.csv`.

Runtime: build-data + tune + backtest + judge-queue + report is about 3 minutes
on 4 cores. Dependencies: numpy, pandas (requests only for the optional API judge
and LLM naming). 15 pytest tests pass (parsing, leakage guards, matcher window
and bug-fix rule, metrics, logistic regression, ledger tamper detection).

## Leakage rules (enforced in code, tested)
- Clustering and IDF see only requests created before T (`LeakageError` guard).
- No vote, reply or view counts: the forums show today's totals.
- Team-activity features use only release notes dated before T.
- Model trains only on (theme, cutoff) rows with cutoff + 180d <= T.
- No language model anywhere in the backtest (its training data knows what
  shipped). LLM naming is optional in live mode only.
- Thresholds tuned on cutoffs before 2023-01-01; held-out test = 2023-01-01 on.

## Frozen parameters
- cluster_sim = 0.45. Tuning grid (mean tuning AUC of transparent heuristic vs
  word-match labels): 0.35 -> 0.725, 0.45 -> 0.716, 0.55 -> 0.666. Rule
  (written before choosing): tightest clustering within 0.01 AUC of the best,
  because tighter themes make more specific claims and word-match labels
  favour big themes.
- match_sim = 0.40, keyword rule: bullet must contain >=1 of the theme's top-6
  centroid terms with idf >= 3.0. Tuning target: request-level separation of
  Obsidian topics moved to "Feature archive" (implemented) vs open topics,
  topics created before 2023 only. Youden J: 0.25 -> .02, 0.30 -> .07,
  0.35 -> .10, 0.40 -> .11, 0.45 -> .10, 0.50 -> .09. AUC of best-match score,
  archived vs open: 0.57 (weak; see weaknesses).
- top_k = 10 per app per quarter; horizons 90 and 180 days (180 primary).

## Interim numbers (run at 08:21 UTC Dec 21; Obsidian/Bitwarden FR pages complete, Home Assistant still filling; re-run)
Held-out (cutoffs 2023-01-01 on), 180-day horizon, WORD-MATCH labels (automatic, all themes):
| app | cutoffs | model top-10 hit | most-requested | last-90d | team recent work | random | base | AUC |
|---|---|---|---|---|---|---|---|---|
| pooled | 14 | 55.5% (CI 50-61) | 31.3% | 37.1% | 41.8% | 7.2% | 7.9% | 0.77 |
| Obsidian | 14 | 62.9% (CI 55-71) | 27.1% | 40.0% | 47.1% | 8.1% | 7.9% | 0.78 |
| Bitwarden | 14 | 42.1% (CI 35-50) | 21.4% | 22.1% | 40.7% | 4.6% | 4.6% | 0.80 |
| Home Assistant | 10 | 64.0% (CI 59-69) | 51.0% | 54.0% | 36.0% | 9.7% | 9.9% | 0.71 |
90-day horizon pooled: model 41.1% vs base 4.5%. Earlier run (more gaps) gave
pooled 55.8% / base 9.0%, so the headline is stable to the data fill.
Brier beats a constant base-rate forecast; deciles are close
(results/calibration.csv). Coefficients (standardised, last cutoff): n_total
+0.37, team_adjacent_count +0.29, team_adjacent +0.25, days_since_last -0.16,
momentum ~0.

## IMPORTANT: word-match labels overstate hits. Why a judge.
I hand-checked 23 word-match "hits" from results/audit_sample.csv (top-10 picks,
held-out): about 1 clear delivery, 8 partial/related, 14 not the ask (e.g.
"Duress master password" -> "master password re-prompt update"). Word overlap
between short titles and short release notes counts *area activity*, not the
specific ask, and it favours big, vague themes ("Improve the live preview").
Also, the Obsidian archive labels are incomplete: many open topics were in fact
shipped (e.g. "hide keyboard on mobile" -> iOS hide-keyboard button), so the
archive check is a weak sanity signal only (themes with an archived member:
9.5% word-match hit rate vs 4.8% without).

So the credible headline must come from the blind judge step:
`judge-queue` wrote 1,792 items at 08:22 (results/judge_queue/queue_000..029.jsonl, 60 per
file; INSTRUCTIONS.md holds the judge prompt) = per held-out cutoff, the top-10 of
each strategy (model, most-requested, last-90d, team-recent-work) + 20 random
themes (unbiased base rate). Each item shows the theme's 5 most central request
titles and the 8 most similar non-bug-fix release-note bullets in the window, and
nothing about which strategy picked it. Verdicts go to data/labels/*.jsonl as
{"item_id","verdict":"shipped|partial|not_shipped","cid","reason"}; `report`
then fills "verified" in scoreboard.json and REPORT.md.
Item ids hash app|cutoff|member topic ids, so the queue MUST be rebuilt after the
FR gap pages finish (themes change); judge only the final queue.

## Known weaknesses
- Matching is lexical (no embeddings available offline here). Judge fixes the
  evaluation, but the model is still trained on word-match labels, so it learns
  "this area is active" more than "this ask ships". Next step: train on judged
  labels (extend the random-sample judging to tuning cutoffs).
- Theme quality: small themes are often two loosely related titles; big themes
  are vague. Medoid titles are sometimes poor names (another language, or an
  old title like "New Canvas" for a later canvas cluster). Live mode can name
  themes with an LLM (llm.py) when ANTHROPIC_API_KEY is set.
- Bitwarden release notes are summary-level (531 bullets for 2020-2026) and most
  dates are derived from the version (2023.5.0 -> 2023-05-15, date_approx).
- Obsidian bullets: ~12% were cut at ~120 characters by the collection tool.
- Home Assistant forum stops June 2025 (requests moved to GitHub), so its last
  cutoff is 2025-04-01 and it has no live predictions.
- Survivorship: topics deleted or moved to Obsidian's "Basement" are absent.
- Live claims (`predict`) exclude themes already matched in the last 2 years of
  release notes and need >=2 requests in the last year. The ledger is NOT written
  yet (run `predict --as-of 2026-12-21 --write` once data is final; ideally with
  LLM naming).
