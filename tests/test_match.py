from dataclasses import replace

import pandas as pd

from roadmap_predictor.cluster import build_themes
from roadmap_predictor.config import PARAMS
from roadmap_predictor.match import outcomes

# Tiny corpus: every idf is small, so relax the distinctiveness floor.
P = replace(PARAMS, keyword_min_idf=0.0)

T = pd.Timestamp("2023-01-01", tz="UTC")


def _req():
    titles = ["Dark mode for the mobile app", "Dark mode on mobile", "Mobile dark mode toggle",
              "Export notes to PDF with bookmarks", "PDF export bookmarks", "Bookmarks in exported PDF"]
    return pd.DataFrame({"app": "demo", "id": range(len(titles)),
                         "created_at": pd.date_range("2022-01-01", periods=len(titles), freq="30D", tz="UTC"),
                         "title": titles, "tags": "", "status_tags": "", "archived": False, "source": "forum"})


def _rel(rows):
    return pd.DataFrame([{"date": pd.Timestamp(d, tz="UTC"), "text": t, "section": s, "url": "",
                          "is_bugfix": s == "No longer broken", "is_heading_like": False} for d, t, s in rows])


def _hit(themes, out, word):
    i = [k for k, lab in enumerate(themes.labels) if word in lab.lower()][0]
    return bool(out.loc[i, "hit"])


def test_match_inside_window_only():
    th = build_themes(_req(), T, P)
    rel = _rel([("2023-03-01", "Dark mode is now available on mobile.", "Shiny new things"),
                ("2024-06-01", "PDF export now includes bookmarks.", "Shiny new things")])
    out = outcomes(th, rel, 180, P)
    assert _hit(th, out, "dark")
    assert not _hit(th, out, "pdf")        # shipped, but after the window


def test_bugfix_does_not_count():
    th = build_themes(_req(), T, P)
    rel = _rel([("2023-03-01", "Fixed dark mode colours on mobile.", "No longer broken")])
    out = outcomes(th, rel, 180, P)
    assert not _hit(th, out, "dark")
