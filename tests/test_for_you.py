from collections import Counter

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from src.for_you import ForYou, visitor_vector


def test_visitor_vector_matches_implicit():
    implicit_als = pytest.importorskip("implicit.als")
    threadpoolctl = pytest.importorskip("threadpoolctl")
    threadpoolctl.threadpool_limits(1, "blas")
    rng = np.random.default_rng(0)
    plays = rng.poisson(0.5, size=(30, 20)).astype(np.float32)
    listens = csr_matrix(np.log1p(plays))
    als = implicit_als.AlternatingLeastSquares(factors=4, regularization=0.05, alpha=10, iterations=5, random_state=0)
    als.fit(listens, show_progress=False)

    songs = np.asarray(als.item_factors)
    gram = songs.T.astype(np.float64) @ songs.astype(np.float64)
    for user in range(5):
        history = listens[user]
        ours = visitor_vector(songs, gram, history.indices, history.data)
        theirs = np.asarray(als.recalculate_user(user, history)).ravel()
        assert np.abs(ours - theirs).max() < 1e-3


# a catalog of 10 songs by 4 artists; ALS only knows the first 7 songs (rows 0 to 6)
CATALOG = pd.DataFrame({
    "main_artist": ["A", "A", "A", "B", "B", "B", "C", "D", "D", "A"],
    "base_title": ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "one"],
})


@pytest.fixture
def recommender(tmp_path):
    rng = np.random.default_rng(1)
    path = tmp_path / "for_you.npz"
    np.savez(path, rows=np.arange(7, dtype=np.int32),
             factors=rng.normal(size=(7, 4)).astype(np.float16),
             extra_inputs=rng.normal(size=(10, 4)).astype(np.float16))
    return ForYou(path, CATALOG, rng.normal(size=(10, 9)).astype(np.float32))


def test_known_songs_use_the_listens(recommender):
    rows, reasons, uses_listens = recommender.recommend([0, 3], n=5)

    assert uses_listens
    assert not {0, 3} & set(rows)
    assert 9 not in rows                      # "one" by A again: another version of a picked song
    assert set(rows) <= set(range(7))         # the hybrid only ranks songs ALS knows
    assert max(Counter(CATALOG["main_artist"][rows]).values()) <= 2
    assert len(reasons) == len(rows)


def test_unknown_songs_fall_back_to_the_artist_rule(recommender):
    rows, reasons, uses_listens = recommender.recommend([7], n=3)

    assert not uses_listens
    assert 7 not in rows
    assert all(reason in ("More from D", "Close in sound and era to your songs") for reason in reasons)
    assert rows[0] == 8                       # the bonus puts the other song by D first
