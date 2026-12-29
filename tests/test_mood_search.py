"""The mood search (src/mood_search.py) with the real model and groups, which are in app/ on GitHub."""
import pytest

from src.audio_similarity import load_catalog
from src.mood_search import MIN_SIMILARITY, PER_ARTIST, MoodSearch


@pytest.fixture(scope="module")
def catalog():
    return load_catalog("app/catalog.parquet")


@pytest.fixture(scope="module")
def search(catalog):
    return MoodSearch("app/mood_model", "app/song_clusters.json", catalog)


def test_a_clear_english_mood_finds_the_matching_group(search):
    group, similarity, rows = search.search("sad songs to cry to")
    assert search.names[group] == "sad acoustic ballads"
    assert similarity >= MIN_SIMILARITY and len(rows) == 8


def test_a_query_about_something_else_is_not_understood(search):
    # the same kind of queries as notebook 12, section 2: under the threshold, no songs
    assert search.search("train tickets to paris") == (None, pytest.approx(0.2, abs=0.05), [])


def test_an_empty_query_does_not_crash(search):
    group, _, rows = search.search("")
    assert group is None and rows == []


def test_the_songs_come_from_the_group_with_few_per_artist(search, catalog):
    import json
    song_group = json.load(open("app/song_clusters.json", encoding="utf-8"))["cluster"]
    rows = search.songs_of(15, 20)
    assert len(rows) == 20 and all(song_group[row] == 15 for row in rows)
    assert catalog.loc[rows, "main_artist"].value_counts().max() <= PER_ARTIST


def test_every_group_has_enough_typical_songs(search):
    assert all(len(search.songs_of(group, 8)) == 8 for group in range(len(search.names)))
