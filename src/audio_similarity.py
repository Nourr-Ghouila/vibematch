"""Audio similarity recommendations ("More like this" and the instant start).

This is the code of notebook 04, rewritten with numpy only so the app stays light:
- each song is a vector of 9 standardized audio features (built by src/build_app_data.py);
- we compare one profile with every song at once (one row against the catalog), so we never
  build the full song x song similarity matrix in memory;
- the four cleaning rules and the explanations are the same as in the notebook.
"""
import numpy as np
import pandas as pd

FEATURES = ["acousticness", "danceability", "energy", "instrumentalness", "liveness",
            "loudness", "speechiness", "tempo", "valence"]

# plain words for each feature, when a song is above (+) or below (-) the average song
WORDS = {
    "acousticness": ("acoustic", "electronic"),
    "danceability": ("very danceable", "not very danceable"),
    "energy": ("energetic", "calm"),
    "instrumentalness": ("instrumental", "with vocals"),
    "liveness": ("sounds live", "studio sound"),
    "loudness": ("loud", "quiet"),
    "speechiness": ("a lot of speech", "little speech"),
    "tempo": ("fast", "slow"),
    "valence": ("cheerful", "melancholic"),
}

# words to compare a recommended song with the chosen one, on each feature
COMPARE = {
    "acousticness": ("more acoustic", "more electronic"),
    "danceability": ("more danceable", "less danceable"),
    "energy": ("more energetic", "calmer"),
    "instrumentalness": ("more instrumental", "more vocal"),
    "liveness": ("more live", "more studio"),
    "loudness": ("louder", "quieter"),
    "speechiness": ("more speech", "less speech"),
    "tempo": ("faster", "slower"),
    "valence": ("more cheerful", "more melancholic"),
}

# we only clean the best songs: enough to fill the list after the rules, and much faster than the whole catalog
CANDIDATES = 500


def load_catalog(path):
    """Reads the light catalog made by src/build_app_data.py."""
    return pd.read_parquet(path)


def build_vectors(catalog):
    """Returns the standardized vectors and the same vectors divided by their length.

    With vectors of length 1, the cosine similarity is just a dot product, so one song
    against the 160,000 songs of the catalog takes a few milliseconds.
    """
    scaled = catalog[FEATURES].to_numpy(dtype=np.float32)
    lengths = np.linalg.norm(scaled, axis=1, keepdims=True)
    # a song exactly at the average on every feature would have a length of 0, so we avoid dividing by 0
    unit = scaled / np.where(lengths == 0, 1, lengths)
    return scaled, unit


def search_songs(catalog, text, limit=30):
    """Finds songs whose title or artists contain the text, the most popular first."""
    text = text.strip().lower()
    if len(text) < 2:
        return catalog.iloc[0:0]
    found = (catalog["name"].str.lower().str.contains(text, regex=False)
             | catalog["artist_names"].str.lower().str.contains(text, regex=False))
    return catalog[found].nlargest(limit, "popularity")


def explain(profile, song_vector, n_reasons=2):
    """Short sentence: what the song shares with the profile, and how it is different.

    The cosine is a sum over the features, so each feature has its own share a_i x b_i.
    The biggest positive shares are the common points, the biggest gap is the difference.
    """
    shares = profile * song_vector
    order = np.argsort(-shares)

    reasons = []
    for position in order[:n_reasons]:
        if shares[position] <= 0:
            break
        feature = FEATURES[position]
        above = song_vector[position] > 0
        reasons.append(WORDS[feature][0] if above else WORDS[feature][1])
    sentence = "Both " + " and ".join(reasons) if reasons else "Similar overall profile"

    # the features already used as common points are left out, so the sentence never contradicts itself
    gaps = song_vector - profile
    candidates = [position for position in range(len(FEATURES)) if position not in order[:n_reasons]]
    biggest = max(candidates, key=lambda position: abs(gaps[position]))
    feature = FEATURES[biggest]
    difference = COMPARE[feature][0] if gaps[biggest] > 0 else COMPARE[feature][1]
    return f"{sentence}, but {difference}"


def recommend(catalog, scaled, unit, chosen_rows, n=9, max_per_artist=2):
    """Recommends n songs close to the chosen song (1 row) or to the average of several songs.

    chosen_rows are row positions in the catalog. With one song it is "More like this",
    with 3 songs it is the instant start (the profile is the average of their vectors).
    """
    profile = scaled[chosen_rows].mean(axis=0)
    profile_length = np.linalg.norm(profile)
    scores = unit @ (profile / profile_length if profile_length > 0 else profile)

    # the CANDIDATES best scores, without sorting the whole catalog
    best = np.argpartition(-scores, CANDIDATES)[:CANDIDATES]
    best = best[np.argsort(-scores[best])]
    result = catalog.iloc[best][["name", "artist_names", "main_artist", "year", "base_title"]].copy()
    result["row"] = best
    result["similarity"] = scores[best]

    # rule 1 (no spoken word) is already applied: those tracks are not in the app catalog
    # rule 2: no version of a chosen song (this also removes the chosen songs themselves)
    chosen = set(zip(catalog["base_title"].iloc[chosen_rows], catalog["artist_names"].iloc[chosen_rows]))
    is_chosen = [(title, artists) in chosen for title, artists in zip(result["base_title"], result["artist_names"])]
    result = result[~np.array(is_chosen)]
    # rule 3: one version per song, the most similar one stays because the list is sorted
    result = result.drop_duplicates(subset=["base_title", "artist_names"])
    # rule 4: no more than max_per_artist songs per main artist
    result = result.groupby("main_artist", sort=False).head(max_per_artist).head(n)

    result["because"] = [explain(profile, scaled[row]) for row in result["row"]]
    return result.reset_index(drop=True)


def profile_spread(scaled, chosen_rows):
    """Smallest cosine similarity between the chosen songs (low = the songs sound very different)."""
    vectors = scaled[chosen_rows]
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    similarities = vectors @ vectors.T
    return float(similarities[np.triu_indices(len(chosen_rows), k=1)].min())
