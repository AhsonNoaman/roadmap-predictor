# Data

All sources are public pages. robots.txt was checked for each forum; the Discourse topic-list JSON (`/c/...json`) is allowed on all three.

| App | Requests | From | To | Release-note lines | From | To |
|---|---|---|---|---|---|---|
| Obsidian | 8,335 (incl. 2,216 in "Feature archive") | 2020-05 | 2026-12 | 6,623 | 2020-03 | 2026-12 |
| Bitwarden | 4,656 | 2018-03 | 2026-12 | 532 | 2020-06 | 2026-11 |
| Home Assistant | 14,845 | 2016-03 | 2025-06 | 3,406 | 2020-06 | 2026-12 |

## Requests

Discourse category lists, newest first, `?order=created&page=N`:

- Obsidian: `forum.obsidian.md/c/feature-requests/8` and `/c/feature-archive/11` (implemented requests).
- Bitwarden: `community.bitwarden.com/c/feature-requests/pm-feature-requests/55` (Password Manager).
- Home Assistant: `community.home-assistant.io/c/feature-requests/13`. Requests moved to GitHub in June 2025, so this app has no live predictions. Three pages from 2017 to 2019 (402, 421, 463) could not be read.

`roadmap_predictor/collect.py` re-collects these with a robots check and a pause between pages. Format: `data/raw/<app>/fr_pages/page_NNNN.tsv` with id, created_at, title, tags.

## Release notes

- Obsidian: every release page on `obsidian.md/changelog/`, desktop and mobile.
- Bitwarden: `bitwarden.com/help/releasenotes/` (one long page).
- Home Assistant: the monthly release posts on `home-assistant.io/blog`: feature headings, "noteworthy changes", and new integrations.

Format: `data/raw/<app>/changelog/*.jsonl`, one line per release-note item: app, version, date, platform, section, text, url. Bug-fix sections are excluded from "shipped".

## Collection notes

This dataset was collected on Dec 21, 2026 through a fetch tool and a browser, because the build machine could not reach these sites directly. Topic-list pages were checked for 30 rows each, consistent ids and joined date ranges; pages where the tool garbled ids were re-fetched. A few rows may still carry small transcription errors.

Forum titles and release notes belong to their authors, so the raw collected pages (`data/raw/`) are not in this repo. `collect.py` re-collects the forum lists; release-note files follow the format above. The judged outcomes in `results/judged_items.jsonl` quote the short titles and release lines each verdict rests on, so every number can be checked.
