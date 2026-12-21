import numpy as np
import pandas as pd
import pytest

from roadmap_predictor.cluster import LeakageError, build_themes
from roadmap_predictor.features import theme_features

T = pd.Timestamp("2023-01-01", tz="UTC")


def _requests():
    rows = []
    for i, (d, t) in enumerate([
        ("2022-01-05", "Dark mode for the mobile app"),
        ("2022-06-05", "Dark mode on mobile"),
        ("2022-11-05", "Mobile dark mode toggle"),
        ("2022-03-05", "Export notes to PDF with bookmarks"),
        ("2022-08-05", "PDF export bookmarks"),
        ("2023-03-05", "Dark mode on mobile please"),           # after T
        ("2023-04-05", "Calendar sync with Google calendar"),    # after T
        ("2023-05-05", "Google calendar sync"),                  # after T
    ]):
        rows.append({"app": "demo", "id": i, "created_at": pd.Timestamp(d, tz="UTC"), "title": t,
                     "tags": "", "status_tags": "", "archived": False, "source": "forum"})
    return pd.DataFrame(rows)


def _releases(extra_future=False):
    rows = [{"date": pd.Timestamp("2022-12-01", tz="UTC"), "text": "Added PDF export options.",
             "section": "Improvements", "url": "", "is_bugfix": False, "is_heading_like": False}]
    if extra_future:
        rows.append({"date": pd.Timestamp("2023-02-01", tz="UTC"), "text": "Dark mode is now on mobile.",
                     "section": "Improvements", "url": "", "is_bugfix": False, "is_heading_like": False})
    return pd.DataFrame(rows)


def test_clustering_only_sees_the_past():
    th = build_themes(_requests(), T)
    assert (th.requests["created_at"] < T).all()
    labels = " ".join(th.labels).lower()
    assert "calendar" not in labels                     # only asked for after T


def test_features_ignore_future_releases():
    th = build_themes(_requests(), T)
    a = theme_features(th, _releases(False))
    b = theme_features(th, _releases(True))
    pd.testing.assert_frame_equal(a, b)


def test_features_refuse_future_requests():
    th = build_themes(_requests(), T)
    th.requests.loc[0, "created_at"] = T + pd.Timedelta(days=1)
    with pytest.raises(LeakageError):
        theme_features(th, _releases())


def test_status_markers_are_stripped_from_titles():
    from roadmap_predictor.load import strip_status
    assert strip_status("✅ Add support for Passkeys") == "Add support for Passkeys"
    assert strip_status("Make tags clickable [SOLVED]") == "Make tags clickable"
    assert strip_status("IMPLEMENTED: broadcast messages") == "broadcast messages"
    assert strip_status("(IMPLEMENTED v1.13) Hotkeys: show conflicts") == "Hotkeys: show conflicts"
    # ordinary uses of the words stay
    assert strip_status("Mark a task as done with one key") == "Mark a task as done with one key"
