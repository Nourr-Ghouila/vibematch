"""VibeMatch web app (Flask).

Run it from the project root:
    flask --app app.server run --debug        (on my computer)
    gunicorn app.server:app                   (on the server, Linux)

The catalog and its vectors are loaded once when the server starts and shared by every visitor.
The recommendation code itself is in src/audio_similarity.py, the same as in notebook 04.
"""
import json
import re
import threading
import time
from functools import lru_cache
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from src import audio_similarity, deezer

APP_DIR = Path(__file__).parent
app = Flask(__name__)

CATALOG = audio_similarity.load_catalog(APP_DIR / "catalog.parquet")
SCALED, UNIT = audio_similarity.build_vectors(CATALOG)

N_RECOMMENDATIONS = 9
SONGS_TO_START = 3
# under this similarity, the 3 songs sound very different and the average profile forgets one of them
# (Billie Jean, Shape of You and Blinding Lights: -0.01, notebook 04, section 5)
SPREAD_WARNING = 0.2

# Deezer preview links stop working after a while, so we ask again after one hour
DEEZER_TTL = 3600
DEEZER_MAX_SONGS = 5000
_deezer_store = {}              # (title, artist) -> (time of the request, Deezer info)
_deezer_lock = threading.Lock()  # several visitors can use the store at the same time

# the pages of the menu, in order: (endpoint, title, icon)
MENU = [
    ("more_like_this", "More like this", "graphic_eq"),
    ("instant_start", "Instant start", "bolt"),
    ("for_you", "For you", "favorite"),
    ("mood", "Mood", "mood"),
    ("genre", "Genre", "album"),
    ("insights", "Insights", "insights"),
]

COMING_SOON = {
    "for_you": ("For you",
                "Personalized recommendations learned from the listening habits of people with a taste like yours.",
                "Built with collaborative filtering (ALS) on real listening histories from Last.fm."),
    "mood": ("Mood",
             'Describe what you want in plain words, like "something calm to study late at night", and get '
             "matching songs, or open a ready-made playlist such as Acoustic chill or Party.",
             "Built with Sentence-BERT for the search and K-Means for the playlists."),
    "genre": ("Genre",
              "Upload an MP3: VibeMatch listens to it, predicts its genre with a confidence score and suggests "
              "similar songs from the catalog.",
              "Built with a neural network trained on mel-spectrograms, images of the sound."),
    "insights": ("Insights",
                 "Charts on genres, moods and a century of musical trends, from the 1920s to 2020.",
                 "Built from the exploratory analysis of the 170,000 Spotify songs."),
}


@app.context_processor
def add_menu():
    """Every template gets the menu, so base.html can draw it."""
    return {"menu": MENU}


def deezer_infos(songs):
    """Covers and previews for a list of (title, artist), asking Deezer only for the songs we don't have yet."""
    now = time.time()
    with _deezer_lock:
        missing = list(dict.fromkeys(song for song in songs
                                     if song not in _deezer_store or now - _deezer_store[song][0] > DEEZER_TTL))
    if missing:
        # the requests are sent outside the lock, so one slow visitor doesn't block the others
        found = dict(zip(missing, deezer.search_tracks(missing)))
        with _deezer_lock:
            for song, info in found.items():
                # when Deezer didn't answer, we keep nothing, so the song is asked again at the next visit
                if info is not deezer.UNAVAILABLE:
                    _deezer_store[song] = (now, info)
            # we forget the oldest songs when the store gets too big
            if len(_deezer_store) > DEEZER_MAX_SONGS:
                for song in sorted(_deezer_store, key=lambda key: _deezer_store[key][0])[:len(_deezer_store) - DEEZER_MAX_SONGS]:
                    del _deezer_store[song]
    with _deezer_lock:
        # a song Deezer didn't answer for is shown with the default cover this time
        return [_deezer_store[song][1] if song in _deezer_store else None for song in songs]


def song_details(rows, because=None):
    """The songs as dictionaries for the templates, with their cover and preview."""
    songs = CATALOG.loc[rows]
    infos = deezer_infos(list(zip(songs["base_title"], songs["main_artist"])))
    details = []
    for position, ((row, song), info) in enumerate(zip(songs.iterrows(), infos)):
        details.append({
            "row": int(row),
            "name": song["name"],
            "artists": song["artist_names"],
            "year": int(song["year"]),
            "cover": info["cover"] if info and info["cover"] else None,
            "preview": info["preview"] if info else None,
            "because": because[position] if because is not None else None,
        })
    return details


@lru_cache(maxsize=500)
def search(text):
    """Songs whose title or artists contain the text, the most popular first (kept in memory for 500 searches)."""
    matches = audio_similarity.search_songs(CATALOG, text)
    return tuple({"row": int(row), "name": name, "artists": artists, "year": int(year)}
                 for row, name, artists, year
                 in zip(matches.index, matches["name"], matches["artist_names"], matches["year"]))


def read_rows(text, limit):
    """Reads "12,45,7" from the URL into valid catalog rows, without duplicates, ignoring anything else."""
    rows = []
    for part in text.split(","):
        if part.strip().isdigit() and int(part) < len(CATALOG) and int(part) not in rows:
            rows.append(int(part))
    return rows[:limit]


# the songs of the cover wall, chosen by src/build_app_data.py to be varied in genre and in era
# (we read the rows only if the names still match, in case the catalog was rebuilt without this file)
with open(APP_DIR / "landing_songs.json", encoding="utf-8") as landing_file:
    LANDING_ROWS = [song["row"] for song in json.load(landing_file)
                    if song["row"] < len(CATALOG) and CATALOG.at[song["row"], "name"] == song["name"]]
LANDING_COVERS = 24
# "Dreams - 2004 Remaster" -> "Dreams": the version details are too long for the small captions
VERSION_DETAILS = re.compile(r" - .*(remaster|version|edit|mono|stereo|mix|live).*$", re.IGNORECASE)


def landing_covers():
    """The songs of the cover wall that Deezer found a cover for (we keep 24 of the 32)."""
    songs = [song for song in song_details(LANDING_ROWS) if song["cover"]][:LANDING_COVERS]
    for song in songs:
        song["name"] = VERSION_DETAILS.sub("", song["name"])
    return songs


# we ask Deezer for the covers of the home page when the server starts, so the first visitor doesn't wait
threading.Thread(target=lambda: song_details(LANDING_ROWS), daemon=True).start()


@app.route("/")
def home():
    return render_template("home.html", covers=landing_covers())


@app.route("/more-like-this")
def more_like_this():
    query = request.args.get("q", "").strip()
    chosen = read_rows(request.args.get("song", ""), limit=1)

    matches, chosen_song, recommendations = [], None, []
    if chosen:
        chosen_song = song_details(chosen)[0]
        result = audio_similarity.recommend(CATALOG, SCALED, UNIT, chosen, n=N_RECOMMENDATIONS)
        recommendations = song_details(result["row"].tolist(), because=result["because"].tolist())
    elif len(query) >= 2:
        matches = search(query.lower())

    return render_template("more_like_this.html", query=query, matches=matches,
                           chosen=chosen_song, recommendations=recommendations)


@app.route("/instant-start")
def instant_start():
    query = request.args.get("q", "").strip()
    picked = read_rows(request.args.get("songs", ""), limit=SONGS_TO_START)

    matches, recommendations, spread_warning = [], [], False
    if len(picked) < SONGS_TO_START and len(query) >= 2:
        matches = [song for song in search(query.lower()) if song["row"] not in picked]
    if len(picked) == SONGS_TO_START:
        spread_warning = audio_similarity.profile_spread(SCALED, picked) < SPREAD_WARNING
        result = audio_similarity.recommend(CATALOG, SCALED, UNIT, picked, n=N_RECOMMENDATIONS)
        recommendations = song_details(result["row"].tolist(), because=result["because"].tolist())

    return render_template("instant_start.html", query=query, matches=matches, picked=song_details(picked),
                           songs_to_start=SONGS_TO_START, spread_warning=spread_warning,
                           recommendations=recommendations)


@app.route("/api/search")
def api_search():
    """Live suggestions while the visitor types (used by static/js/app.js)."""
    query = request.args.get("q", "").strip()
    return jsonify(list(search(query.lower())) if len(query) >= 2 else [])


def coming_soon_page(endpoint):
    """Builds the view of a page that is not ready yet."""
    def view():
        title, what, how = COMING_SOON[endpoint]
        return render_template("coming_soon.html", title=title, what=what, how=how)
    return view


for endpoint in COMING_SOON:
    app.add_url_rule(f"/{endpoint.replace('_', '-')}", endpoint, coming_soon_page(endpoint))
