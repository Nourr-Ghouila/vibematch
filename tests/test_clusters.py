"""The song clusters of notebook 10, saved for the future mood playlists (app/ is on GitHub)."""
import json
from pathlib import Path

import pandas as pd

APP = Path(__file__).resolve().parent.parent / "app"


def test_one_cluster_per_catalog_song():
    clusters = json.loads((APP / "song_clusters.json").read_text(encoding="utf-8"))
    catalog = pd.read_parquet(APP / "catalog.parquet", columns=["name"])

    # the app finds a song by its row, so the list must have exactly one cluster per row of the catalog
    assert len(clusters["cluster"]) == len(catalog)
    # 25 clusters, each with a name and at least one song
    assert set(clusters["cluster"]) == set(range(25))
    assert sorted(clusters["names"], key=int) == [str(c) for c in range(25)]
