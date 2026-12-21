import json

from roadmap_predictor.load import load_releases, load_requests, split_tags


def test_split_tags_drops_status_and_facets():
    feat, status = split_tags("sync,released,os:mac,Canvas")
    assert feat == ["sync", "canvas"]
    assert status == ["released"]


def _write_pages(tmp_path):
    fr = tmp_path / "demo" / "fr_pages"
    fr.mkdir(parents=True)
    (fr / "page_0000.tsv").write_text(
        "3\t2022-03-01T10:00:00.000Z\tDark mode for mobile\tmobile,released\n"
        "2\t2022-02-01T10:00:00.000Z\tAbout the Feature requests category\t\n"
        "1\t2022-01-01T10:00:00.000Z\tDark theme please\t\n")
    ar = tmp_path / "demo" / "archive_pages"
    ar.mkdir()
    (ar / "page_0000.tsv").write_text("1\t2022-01-01T10:00:00.000Z\tDark theme please\t\n")
    cl = tmp_path / "demo" / "changelog"
    cl.mkdir()
    rows = [
        {"app": "demo", "version": "1.0", "date": "2022-05-01", "platform": "desktop",
         "section": "Shiny new things", "text": "Added dark mode on mobile.", "url": "u"},
        {"app": "demo", "version": "1.0", "date": "2022-05-01", "platform": "desktop",
         "section": "No longer broken", "text": "Fixed dark mode flicker on mobile.", "url": "u"},
    ]
    (cl / "changelog_2022.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_load_requests_dedupes_and_labels(tmp_path):
    _write_pages(tmp_path)
    df = load_requests("demo", tmp_path)
    assert list(df["id"]) == [1, 3]                 # meta topic dropped, duplicate merged
    assert bool(df.loc[df["id"] == 1, "archived"].iloc[0]) is True
    assert df.loc[df["id"] == 3, "tags"].iloc[0] == "mobile"
    assert df.loc[df["id"] == 3, "status_tags"].iloc[0] == "released"


def test_load_releases_flags_bugfixes(tmp_path):
    _write_pages(tmp_path)
    rel = load_releases("demo", tmp_path)
    assert rel["is_bugfix"].tolist() == [False, True] or sorted(rel["is_bugfix"].tolist()) == [False, True]
    assert rel.loc[rel["text"].str.startswith("Fixed"), "is_bugfix"].iloc[0]
