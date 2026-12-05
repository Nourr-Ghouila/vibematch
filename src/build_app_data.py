"""Builds the data files used by the web app.

1. app/catalog.parquet: the light catalog. The app doesn't need the 33 MB cleaned CSV: it only needs
   the song names, the artists, the year and the 9 standardized audio features. We standardize here,
   once, with the same StandardScaler as notebook 04 (fitted on the whole cleaned catalog), so the app
   never has to load scikit-learn.
2. app/landing_songs.json: the songs of the cover wall on the home page, chosen to be varied in genre
   and in era. The catalog has no genre per song, so we use the Last.fm tags of each artist
   (collected by src/collect_artist_tags.py). They stay on my computer, so we choose the songs here.

Usage (from the project root, after running notebooks/03_data_cleaning.ipynb):
    python src/build_app_data.py
"""
import ast
import json
import os
import re
from collections import Counter

import pandas as pd
from sklearn.preprocessing import StandardScaler

CLEAN_PATH = "data/processed/data_clean.csv"
TAGS_PATH = "data/raw/lastfm-tags/artist_tags.jsonl"
OUTPUT_PATH = "app/catalog.parquet"
LANDING_PATH = "app/landing_songs.json"

# the 9 audio features of notebook 04, in the same order
FEATURES = ["acousticness", "danceability", "energy", "instrumentalness", "liveness",
            "loudness", "speechiness", "tempo", "valence"]

# broad genre families, read from the Last.fm tags. The order matters when a tag fits two families:
# "k-pop" must be k-pop before pop, "dancehall" reggae before dance, "indie pop" indie before pop.
GENRE_FAMILIES = [
    ("christmas", ["christmas", "xmas", "holiday"]),
    ("latin", ["reggaeton", "latin", "salsa", "bachata", "cumbia", "banda", "tango", "bossa nova", "flamenco"]),
    ("k-pop", ["k-pop", "kpop", "j-pop"]),
    ("hip-hop", ["hip-hop", "hip hop", "rap", "trap", "drill", "grime"]),
    ("reggae", ["reggae", "dancehall", "ska"]),
    ("soul", ["rnb", "r&b", "soul", "motown", "funk", "disco"]),
    ("electronic", ["electronic", "dance", "house", "edm", "techno", "trance", "electropop", "synth", "dubstep"]),
    ("metal", ["metal"]),
    ("punk", ["punk"]),
    ("jazz", ["jazz", "swing", "bebop", "big band"]),
    ("blues", ["blues"]),
    ("country", ["country", "bluegrass", "americana"]),
    ("folk", ["folk", "singer-songwriter", "acoustic"]),
    ("classical", ["classical", "opera", "soundtrack", "piano"]),
    ("indie", ["indie", "alternative", "britpop", "new wave", "dream pop", "bedroom pop", "grunge"]),
    ("rock", ["rock"]),
    ("pop", ["pop"]),
]
# Christmas songs top the old decades because the popularity was measured in December:
# they would make the home page look like a Christmas catalog
HOLIDAY_TITLES = re.compile(r"christmas|xmas|jingle|santa|snow|sleigh|reindeer|navidad|noel|holiday|mistletoe|silent night|wonderful time of the year",
                            re.IGNORECASE)
LANDING_DECADES = range(1950, 2030, 10)
LANDING_PER_DECADE = 4      # 32 songs: the page shows 24, the others replace songs Deezer doesn't find
MAX_PER_GENRE = 3
CANDIDATES_PER_DECADE = 60


def base_title(name):
    """Keeps the title without the version details: "I'm In Love - Extended Version" -> "i'm in love"."""
    return re.split(r" - | \(| \[", name)[0].strip().lower()


def genre_family(tags):
    """The family of the strongest tag that we recognize ("oldies" or "female vocalists" are not genres)."""
    for tag in tags:
        for family, keywords in GENRE_FAMILIES:
            if any(keyword in tag for keyword in keywords):
                return family
    return None


def read_artist_tags():
    """Artist -> list of their Last.fm tags, the strongest first."""
    tags = {}
    with open(TAGS_PATH, encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            tags[row["artist"]] = [tag["name"].lower() for tag in row["tags"]]
    return tags


def pick_landing_songs(app_catalog):
    """Chooses the cover wall: decade after decade, the most popular song of a genre not seen yet."""
    tags = read_artist_tags()
    songs = app_catalog.assign(decade=app_catalog["year"] // 10 * 10)
    songs = songs[~songs["name"].str.contains(HOLIDAY_TITLES)]
    songs = songs.assign(genre=songs["main_artist"].map(lambda artist: genre_family(tags.get(artist, []))))
    # an artist tagged christmas in their 5 strongest tags is left out too
    songs = songs[songs["main_artist"].map(lambda artist: "christmas" not in " ".join(tags.get(artist, [])[:5]))]
    songs = songs[songs["genre"].notna() & (songs["genre"] != "christmas")]

    candidates = {decade: songs[songs["decade"] == decade]
                  .sort_values("popularity", ascending=False)
                  .drop_duplicates("main_artist")
                  .head(CANDIDATES_PER_DECADE)
                  for decade in LANDING_DECADES}

    picked, genre_count, used_artists = [], Counter(), set()
    genres_in_decade = {decade: set() for decade in LANDING_DECADES}
    # one song per decade at each round, so every era gets the same number of songs
    for _ in range(LANDING_PER_DECADE):
        for decade in LANDING_DECADES:
            options = candidates[decade]
            options = options[~options["main_artist"].isin(used_artists)
                              & ~options["genre"].isin(genres_in_decade[decade])]
            # a genre already present 3 times is avoided, unless the decade has nothing else
            preferred = options[options["genre"].map(lambda genre: genre_count[genre] < MAX_PER_GENRE)]
            options = preferred if len(preferred) else options
            if options.empty:
                continue
            row = options.index[0]
            song = options.loc[row]
            picked.append({"row": int(row), "name": song["name"], "artist": song["main_artist"],
                           "year": int(song["year"]), "genre": song["genre"]})
            genre_count[song["genre"]] += 1
            genres_in_decade[decade].add(song["genre"])
            used_artists.add(song["main_artist"])
    return picked


def build():
    catalog = pd.read_csv(CLEAN_PATH)

    # same scaling as notebook 04: fitted on the whole catalog, because we don't split the songs
    scaled = pd.DataFrame(StandardScaler().fit_transform(catalog[FEATURES]), columns=FEATURES, index=catalog.index)

    # artists is stored as text that looks like a list, so we read it once here instead of in the app
    artist_lists = catalog["artists"].apply(ast.literal_eval)

    app_catalog = pd.DataFrame({
        "name": catalog["name"],
        "artist_names": artist_lists.str.join(", "),     # shown in the app, and used to compare versions of a song
        "main_artist": artist_lists.str[0],              # used for the "max 2 songs per artist" rule
        "year": catalog["year"].astype("int16"),
        "popularity": catalog["popularity"].astype("int8"),
        "base_title": catalog["name"].apply(base_title),
    })
    # float32 is precise enough for a similarity and takes half the space of float64
    for feature in FEATURES:
        app_catalog[feature] = scaled[feature].astype("float32")

    # spoken word tracks are never recommended (rule 1 of notebook 04), so the app doesn't need them
    app_catalog = app_catalog[~catalog["is_spoken_word"]].reset_index(drop=True)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    app_catalog.to_parquet(OUTPUT_PATH, index=False, compression="zstd")
    size = os.path.getsize(OUTPUT_PATH) / 1_000_000
    print(f"Saved {len(app_catalog)} songs to {OUTPUT_PATH} ({size:.1f} MB)")

    # the rows of landing_songs.json point to app/catalog.parquet, so both files are always built together
    landing = pick_landing_songs(app_catalog)
    with open(LANDING_PATH, "w", encoding="utf-8") as file:
        json.dump(landing, file, ensure_ascii=False, indent=1)
    print(f"Saved {len(landing)} songs to {LANDING_PATH}, genres: {dict(Counter(song['genre'] for song in landing))}")


if __name__ == "__main__":
    build()
