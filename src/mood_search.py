"""Mood search: type a mood in plain words ("sad songs to cry to") and get songs that fit it.

How it fits in the project:
- notebook 10 grouped the songs into 25 sound groups (K-Means on the 9 audio features) and gave each
  group a short name, like "slow sad acoustic" or "danceable and energetic" (app/song_clusters.json);
- here a small pretrained text model from Hugging Face turns the visitor's words and the 25 names into
  vectors, and the closest name (cosine similarity) gives the group;
- we return the most popular of the group's most typical songs, at most 2 per artist, like the other pages.

The model is minishlab/potion-base-8M (model2vec). It is a table with one vector of 256 numbers for each of
its 29,528 tokens, made from a bigger sentence model (BAAI/bge-base-en-v1.5). A text's vector is the mean of
its token vectors, so encoding only needs numpy: no PyTorch on the server, about 70 MB of memory and less than
1 ms per query. The cost: it only knows English. Notebook 12 explains the choice and evaluates the search.
"""
import json

import numpy as np
from model2vec import StaticModel

from src.audio_similarity import FEATURES

MODEL_NAME = "minishlab/potion-base-8M"

# under this similarity, the query is too far from every group name to trust the closest one
# (chosen in notebook 12, section 2, on queries that are not about music)
MIN_SIMILARITY = 0.3
PER_ARTIST = 2  # same rule as the other pages, so one artist can't fill the list

# inside a group we only show the 10% of songs closest to its center (the most typical ones),
# and among them the most popular first (notebook 12, section 4); a group has at least 2,700 songs,
# so 10% always leaves enough songs, but we keep 50 at least to be safe
TYPICAL_SHARE = 0.1
MIN_TYPICAL = 50


def typical_then_popular(members, scaled, popularity, share=TYPICAL_SHARE):
    """Orders the songs of one group: the share closest to the group's center, most popular first.

    members: catalog rows of the group, scaled: the 9 standardized audio features of every song.
    Why: sorting the whole group by popularity brought up hits at the edge of the group (Billie Eilish
    for "calm jazz and piano instrumentals"), and sorting only by distance gave songs nobody knows.
    """
    center = scaled[members].mean(axis=0)
    distance = np.linalg.norm(scaled[members] - center, axis=1)
    closest = np.argsort(distance)[:max(MIN_TYPICAL, int(len(members) * share))]
    by_popularity = np.argsort(-popularity[members][closest], kind="stable")
    return members[closest][by_popularity]


def unit_rows(vectors):
    """Divides each row by its length, so the dot product of two rows is their cosine similarity."""
    vectors = np.asarray(vectors, dtype=np.float32)
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    # an empty query gives a vector of zeros, so we avoid dividing by 0
    return vectors / np.where(lengths == 0, 1, lengths)


class MoodSearch:
    """Loads the text model and the 25 sound groups once, then answers mood queries."""

    def __init__(self, model_dir, clusters_path, catalog):
        self.model = StaticModel.from_pretrained(model_dir)
        with open(clusters_path, encoding="utf-8") as clusters_file:
            clusters = json.load(clusters_file)
        self.names = [clusters["names"][str(number)] for number in range(len(clusters["names"]))]
        song_cluster = np.array(clusters["cluster"])

        # the 25 names never change, so we encode them once when the server starts
        self.name_vectors = self.encode(self.names)

        scaled = catalog[FEATURES].to_numpy(dtype=np.float32)
        popularity = catalog["popularity"].to_numpy()
        self.ranked_songs = [typical_then_popular(np.where(song_cluster == number)[0], scaled, popularity)
                             for number in range(len(self.names))]
        self.artists = catalog["main_artist"].to_numpy()
        self.titles = catalog["base_title"].to_numpy()

    def encode(self, texts):
        """Turns a list of texts into vectors of length 1 (one row per text)."""
        return unit_rows(self.model.encode(list(texts)))

    def similarities(self, query):
        """Cosine similarity between the query and each of the 25 group names."""
        return self.name_vectors @ self.encode([query])[0]

    def songs_of(self, cluster, n):
        """The first n songs of a group in the typical-then-popular order (song rows of the catalog)."""
        return self.pick_songs(self.ranked_songs[cluster], n)

    def pick_songs(self, ranked_rows, n):
        """Takes songs in the given order, with at most PER_ARTIST songs by the same artist.

        Two versions of the same song (same title and artist) count once.
        Notebook 12 also uses it for the popularity baseline, so every method follows the same rule.
        """
        rows, per_artist, seen = [], {}, set()
        for row in ranked_rows:
            artist = self.artists[row]
            version = (self.titles[row], artist)
            if per_artist.get(artist, 0) >= PER_ARTIST or version in seen:
                continue
            rows.append(int(row))
            per_artist[artist] = per_artist.get(artist, 0) + 1
            seen.add(version)
            if len(rows) == n:
                break
        return rows

    def search(self, query, n=8):
        """Returns (group number or None, similarity, song rows).

        The group is None when the query is too far from every name: the page then says so
        instead of showing songs that have nothing to do with it.
        """
        scores = self.similarities(query)
        best = int(np.argmax(scores))
        if scores[best] < MIN_SIMILARITY:
            return None, float(scores[best]), []
        return best, float(scores[best]), self.songs_of(best, n)
