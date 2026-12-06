"""Builds app/for_you.npz, the data the "For you" page needs (run from the project root, after notebook 05).

- ALS is trained again on ALL the Last.fm listens, with the settings chosen in notebooks 06 and 08.
  The evaluation is over, so the app can use the most recent listens too.
- The song vectors are saved in float16 (half the size), after checking that it doesn't change the top 10.
- The 4 extra columns of the same-artist rule (year, duration_log, explicit, mode) are standardized
  on the whole catalog, like the 9 audio features already in app/catalog.parquet.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.for_you import visitor_vector

INTERACTIONS_PATH = "data/processed/lastfm_interactions.parquet"
CLEAN_PATH = "data/processed/data_clean.csv"
OUTPUT_PATH = "app/for_you.npz"
FAVORITES_PATH = "app/listener_favorites.json"
N_FAVORITES = 40
EXTRA_INPUTS = ["year", "duration_log", "explicit", "mode"]


def train_als(interactions):
    user_ids = pd.Index(sorted(interactions["user"].unique()))
    song_ids = pd.Index(sorted(interactions["id"].unique()))
    listens = csr_matrix((np.log1p(interactions["plays"].to_numpy(np.float32)),
                          (user_ids.get_indexer(interactions["user"]), song_ids.get_indexer(interactions["id"]))),
                         shape=(len(user_ids), len(song_ids)))
    als = AlternatingLeastSquares(factors=64, regularization=0.05, alpha=10, iterations=20, random_state=42)
    als.fit(listens, show_progress=False)
    return song_ids, als.item_factors


def same_top10_with_float16(factors, n_visitors=200, seed=42):
    """Share of random 3-song visitors who get the same top 10 with float16 vectors as with float32."""
    small = factors.astype(np.float16).astype(np.float32)
    grams = [f.T.astype(np.float64) @ f.astype(np.float64) for f in (factors, small)]
    rng = np.random.default_rng(seed)
    same = 0
    for _ in range(n_visitors):
        chosen = rng.choice(len(factors), size=3, replace=False)
        tops = []
        for f, gram in zip((factors, small), grams):
            scores = f @ visitor_vector(f, gram, chosen)
            scores[chosen] = -np.inf
            tops.append(set(np.argsort(-scores)[:10]))
        same += tops[0] == tops[1]
    return same / n_visitors


def build():
    threadpool_limits(1, "blas")
    song_ids, factors = train_als(pd.read_parquet(INTERACTIONS_PATH))
    print(f"ALS trained on all the listens: {factors.shape[0]:,} songs x {factors.shape[1]} factors")
    print(f"Same top 10 with float16 for {same_top10_with_float16(factors):.0%} of 200 random visitors")

    # the app catalog is the cleaned catalog without the spoken word tracks, in the same order (build_app_data.py)
    catalog = pd.read_csv(CLEAN_PATH)
    extra = StandardScaler().fit_transform(catalog[EXTRA_INPUTS])
    kept = ~catalog["is_spoken_word"].to_numpy()
    app_ids = pd.Index(catalog.loc[kept, "id"])

    # ALS songs that are in the app catalog, and their row in it
    rows = app_ids.get_indexer(song_ids)
    in_app = rows >= 0
    np.savez_compressed(OUTPUT_PATH,
                        rows=rows[in_app].astype(np.int32),
                        factors=factors[in_app].astype(np.float16),
                        extra_inputs=extra[kept].astype(np.float16))
    size = os.path.getsize(OUTPUT_PATH) / 1_000_000
    print(f"Saved {in_app.sum():,} song vectors and {kept.sum():,} rows of extra inputs to {OUTPUT_PATH} ({size:.1f} MB)")


def save_listener_favorites(interactions, catalog):
    """The songs with the most Last.fm listeners, one per artist: the suggestions of the For you page.

    ALS knows them well, so a visitor who starts from them gets the listening-based recommendations.
    """
    kept = catalog[~catalog["is_spoken_word"].to_numpy()].reset_index(drop=True)
    listeners = interactions.groupby("id")["user"].nunique().sort_values(ascending=False, kind="stable")
    rows = pd.Series(kept.index, index=kept["id"]).reindex(listeners.index).dropna().astype(int)
    artists = kept["artists"].str.strip("[]").str.split(", ").str[0].str.strip("'\"")
    favorites = []
    for song_id, row in rows.items():
        if artists[row] in {song["artist"] for song in favorites}:
            continue
        favorites.append({"row": int(row), "name": kept.at[row, "name"], "artist": artists[row],
                          "listeners": int(listeners[song_id])})
        if len(favorites) == N_FAVORITES:
            break
    with open(FAVORITES_PATH, "w", encoding="utf-8") as file:
        json.dump(favorites, file, ensure_ascii=False, indent=1)
    print(f"Saved the {len(favorites)} songs with the most listeners to {FAVORITES_PATH}")


if __name__ == "__main__":
    build()
    save_listener_favorites(pd.read_parquet(INTERACTIONS_PATH), pd.read_csv(CLEAN_PATH))
