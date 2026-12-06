"""For you: the ALS vector of a visitor from a few songs, in numpy only (no implicit on the server)."""
import numpy as np
import pandas as pd

ALPHA = 10
REGULARIZATION = 0.05


def visitor_vector(song_factors, gram, rows, values=None, alpha=ALPHA, regularization=REGULARIZATION):
    """Solves the ALS equation for one user, the same one implicit uses:

    (YtY + regularization * I + sum over the user's songs of (c - 1) y y^T) x = sum of c y,  with c = alpha * value.

    song_factors: the ALS song vectors (Y), gram: Y^T Y computed once, rows: the user's songs.
    values: log1p(plays) of each song; a song picked in the app counts as one listen.
    """
    y = song_factors[rows].astype(np.float64)
    values = np.full(len(rows), np.log1p(1)) if values is None else np.asarray(values, dtype=np.float64)
    confidence = alpha * values
    a = gram + regularization * np.eye(len(gram)) + (y.T * (confidence - 1)) @ y
    b = confidence @ y
    return np.linalg.solve(a, b)


# chosen on the validation in notebook 08
HYBRID_WEIGHT = 0.25
ARTIST_BONUS = 10
PER_ARTIST = 2


def standardize(scores):
    return (scores - scores.mean()) / scores.std()


class ForYou:
    """Loads app/for_you.npz once and recommends from the songs a visitor picked."""

    def __init__(self, path, catalog, scaled):
        data = np.load(path)
        self.als_rows = data["rows"]                      # catalog row of each ALS song
        self.factors = data["factors"].astype(np.float32)
        self.gram = self.factors.T.astype(np.float64) @ self.factors.astype(np.float64)
        self.position = np.full(len(catalog), -1, dtype=np.int32)
        self.position[self.als_rows] = np.arange(len(self.als_rows))

        # the same-artist rule: the 9 audio features of the app + year, duration, explicit and mode
        inputs = np.hstack([scaled, data["extra_inputs"].astype(np.float32)])
        lengths = np.linalg.norm(inputs, axis=1, keepdims=True)
        self.unit = inputs / np.where(lengths == 0, 1, lengths)
        self.artist = pd.factorize(catalog["main_artist"])[0]
        self.artist_names = catalog["main_artist"].to_numpy()
        self.versions = list(zip(catalog["base_title"].str.lower(), catalog["main_artist"]))

    def recommend(self, picked, n=9):
        """Returns (rows, reasons, uses_listens). uses_listens is False when ALS knows none of the songs."""
        picked = np.asarray(picked)
        profile = self.unit[picked].mean(axis=0)
        share = np.bincount(self.artist[picked], minlength=self.artist.max() + 1) / len(picked)
        rule = self.unit @ (profile / np.linalg.norm(profile)) + ARTIST_BONUS * share[self.artist]

        known = self.position[picked]
        known = known[known >= 0]
        if len(known):
            # the hybrid of notebook 08, on the songs ALS knows
            als = self.factors @ visitor_vector(self.factors, self.gram, known)
            score = standardize(als) + HYBRID_WEIGHT * standardize(rule[self.als_rows])
            ranked = self.als_rows[np.argsort(-score)]
        else:
            # no listening data on these songs: the same-artist rule alone, on the whole catalog
            ranked = np.argsort(-rule)

        picked_artists = set(self.artist_names[picked])
        seen_versions = {self.versions[row] for row in picked}
        rows, per_artist = [], {}
        for row in ranked[:3000]:
            artist = self.artist[row]
            if row in picked or self.versions[row] in seen_versions or per_artist.get(artist, 0) >= PER_ARTIST:
                continue
            rows.append(int(row))
            seen_versions.add(self.versions[row])
            per_artist[artist] = per_artist.get(artist, 0) + 1
            if len(rows) == n:
                break

        reasons = []
        for row in rows:
            if self.artist_names[row] in picked_artists:
                reasons.append(f"More from {self.artist_names[row]}")
            elif len(known):
                reasons.append("Played by people who listen to your songs")
            else:
                reasons.append("Close in sound and era to your songs")
        return rows, reasons, bool(len(known))
