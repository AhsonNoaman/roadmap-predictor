import pandas as pd

from roadmap_predictor.cluster import build_themes
from roadmap_predictor.collect import parse_topic_list, to_tsv
from roadmap_predictor.config import Params


def test_parse_topic_list_keeps_only_creation_time_fields():
    payload = {"topic_list": {"topics": [
        {"id": 7, "created_at": "2024-01-02T03:04:05.000Z", "title": "Dark   mode", "tags": ["ui", "mobile"],
         "posts_count": 99, "like_count": 500, "views": 10000},
    ]}}
    rows = parse_topic_list(payload)
    assert rows == [{"id": 7, "created_at": "2024-01-02T03:04:05.000Z", "title": "Dark mode", "tags": "ui,mobile"}]
    assert to_tsv(rows) == "7\t2024-01-02T03:04:05.000Z\tDark mode\tui,mobile\n"


def _req(titles):
    return pd.DataFrame([{"app": "demo", "id": i, "created_at": pd.Timestamp("2022-01-01", tz="UTC") + pd.Timedelta(days=i),
                          "title": t, "tags": "", "status_tags": "", "archived": False, "source": "forum"}
                         for i, t in enumerate(titles)])


def test_asks_split_one_area_into_specific_asks():
    # "graph view" is the area; the asks inside it differ. Plain TF-IDF lumps them.
    titles = ["Graph view: filter by tag", "Filter graph view by tag", "Graph view depth slider",
              "Depth slider for graph view", "Graph view: export as image", "Export graph view to PNG image",
              "Graph view colors", "Graph view animation speed", "Graph view local mode",
              "Graph view on mobile", "Search: regex support", "Regex in search"] * 1
    th = build_themes(_req(titles), "2023-01-01", Params(area_top_n=3, min_df=1))
    groups = [sorted(th.requests.loc[m, "title"]) for m in th.members]
    together = lambda a, b: any(a in g and b in g for g in groups)
    assert together("Graph view: filter by tag", "Filter graph view by tag")
    assert not together("Graph view: filter by tag", "Graph view depth slider")
    assert together("Search: regex support", "Regex in search")
