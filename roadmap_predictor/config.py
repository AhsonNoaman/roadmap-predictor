"""Settings for the backtest and live mode.

The thresholds below were chosen on the tuning period only (cutoffs before
TUNE_END) and then frozen. `python -m roadmap_predictor.cli tune` reruns the
search and writes results/tuning.json, but it never edits this file: changing
a frozen value is a deliberate, visible commit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
PREDICTIONS = ROOT / "predictions"

APPS = ("obsidian", "bitwarden", "homeassistant")

APP_NAMES = {
    "obsidian": "Obsidian",
    "bitwarden": "Bitwarden",
    "homeassistant": "Home Assistant",
}

# Quarterly cutoffs. A cutoff is only used when the full horizon after it is
# covered by the changelog and requests exist before it.
CUTOFF_RANGE = {
    "obsidian": ("2021-01-01", "2026-04-01"),
    "bitwarden": ("2021-01-01", "2026-04-01"),
    # The Home Assistant forum stopped taking feature requests in June 2025
    # (they moved to GitHub), so its last cutoff is 2025-04-01.
    "homeassistant": ("2021-01-01", "2025-04-01"),
}

TUNE_END = "2023-01-01"  # cutoffs before this are the tuning period; on/after = held-out test

# Changelog sections that are bug fixes. They are not counted as "shipped a
# requested feature" (a fix is not a new capability).
BUGFIX_SECTIONS = {
    "no longer broken", "fixed", "fixes", "bug fixes", "bugfixes", "bug fix",
}

# Forum tags that describe status. They can reveal the outcome, so they are
# removed from model inputs and kept only as evaluation labels.
STATUS_TAGS = {
    "released", "implemented", "completed", "complete", "planned", "shipped",
    "done", "in-progress", "in_progress", "under-review", "declined", "duplicate",
    "valuable", "solved",
}


@dataclass(frozen=True)
class Params:
    # text / vectoriser
    min_df: int = 2
    max_features: int = 8000
    # unit of prediction: "ask" (v2: one specific ask + its near-duplicates)
    # or "theme" (v1: broad TF-IDF clusters, kept for comparison)
    unit: str = "ask"
    area_top_n: int = 60
    ask_sim: float = 0.5
    ask_full_sim: float = 0.3
    ask_coherence: float = 1.0      # members' mean similarity to the cluster >= ask_sim * this
    # clustering (v1 themes)
    cluster_sim: float = 0.45      # frozen: tightest within 0.01 tuning AUC of best (results/tuning.json)
    min_theme_size: int = 1        # v2: singletons are asks too (v1 used 2)
    # matching a theme to a changelog bullet
    match_sim: float = 0.40        # frozen: best Youden J vs Obsidian archive labels, tuning topics only
    keyword_top_n: int = 6
    keyword_min_idf: float = 3.0
    # what the team shipped recently (a leakage-free input)
    adjacent_days: int = 180
    adjacent_sim: float = 0.30
    # prediction
    horizons: tuple = (90, 180)
    primary_horizon: int = 180
    top_k: int = 10
    l2: float = 1.0
    random_seeds: int = 50
    extra: dict = field(default_factory=dict)


PARAMS = Params()
