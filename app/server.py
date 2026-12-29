"""VibeMatch web app (Flask).

Run it from the project root:
    flask --app app.server run --debug        (on my computer)
    gunicorn app.server:app                   (on the server, Linux)

The catalog and its vectors are loaded once when the server starts and shared by every visitor.
The recommendation code itself is in src/audio_similarity.py, the same as in notebook 04.
"""
import json
import logging
import re
import secrets
import threading
import time
from functools import lru_cache
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from flask.logging import default_handler
from werkzeug.exceptions import HTTPException

from src import audio_similarity, deezer, for_you, mood_search

APP_DIR = Path(__file__).parent
app = Flask(__name__)

# the app's log lines get the time (UTC), so an error code from the 500 page can be found in the Render logs
log_format = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
log_format.converter = time.gmtime
default_handler.setFormatter(log_format)
app.logger.setLevel(logging.INFO)

CATALOG = audio_similarity.load_catalog(APP_DIR / "catalog.parquet")
SCALED, UNIT = audio_similarity.build_vectors(CATALOG)
# what the app runs on (written by src/build_for_you_data.py), shown in small in the footer
with open(APP_DIR / "model_info.json", encoding="utf-8") as info_file:
    MODEL_INFO = json.load(info_file)
# the ALS song vectors and the same-artist rule of notebook 08 (built by src/build_for_you_data.py)
FOR_YOU = for_you.ForYou(APP_DIR / "for_you.npz", CATALOG, SCALED)
# the mood search of notebook 12: a small English text model (saved in app/mood_model, so no download)
# and the 25 sound groups of notebook 10; it adds about 75 MB of memory
MOOD = mood_search.MoodSearch(APP_DIR / "mood_model", APP_DIR / "song_clusters.json", CATALOG)

N_RECOMMENDATIONS = 8  # one row of 8 covers on a computer
SONGS_TO_START = 3
MAX_QUERY = 100  # longer searches are cut: no song title or artist name is that long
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
]


@app.context_processor
def add_menu():
    """Every template gets the menu and the model description, so base.html can draw them."""
    return {"menu": MENU, "model_info": MODEL_INFO}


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


# the sound profile of the chosen song on More like this: for each feature, the share of the catalog below it
PROFILE = [("Danceable", "danceability"), ("Energetic", "energy"), ("Cheerful", "valence"),
           ("Acoustic", "acousticness"), ("Loud", "loudness"), ("Fast", "tempo")]
PERCENTILES = CATALOG[[feature for _, feature in PROFILE]].rank(pct=True)


def sound_profile(row):
    return [(label, round(100 * PERCENTILES.at[row, feature])) for label, feature in PROFILE]


# the For you reasons, as a short tag (the full sentence stays in the tooltip)
SHORT_REASONS = {"Played by people": "Fans also play", "Close in sound": "Same sound and era"}


def reason_tags(sentence):
    """ "Both very danceable and loud, but more live" -> ["danceable", "loud", "more live"]."""
    if not sentence:
        return []
    for start, tag in SHORT_REASONS.items():
        if sentence.startswith(start):
            return [tag]
    if sentence.startswith("Similar overall profile"):
        difference = sentence.partition(", but ")[2]
        return ["similar"] + ([difference] if difference else [])
    if not sentence.startswith("Both "):
        return [sentence]                      # "More from Radiohead"
    common, _, difference = sentence.removeprefix("Both ").partition(", but ")
    tags = [word.replace("not very ", "not ").removeprefix("very ").replace("sounds live", "live")
            for word in common.split(" and ")]
    return tags + ([difference] if difference else [])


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
            "cover_big": info.get("cover_big") if info else None,
            "preview": info["preview"] if info else None,
            "because": because[position] if because is not None else None,
            "tags": reason_tags(because[position]) if because is not None else [],
        })
    return details


@lru_cache(maxsize=500)
def search(text):
    """Songs whose title or artists contain the text, the most popular first (kept in memory for 500 searches)."""
    matches = audio_similarity.search_songs(CATALOG, text)
    return tuple({"row": int(row), "name": name, "artists": artists, "year": int(year)}
                 for row, name, artists, year
                 in zip(matches.index, matches["name"], matches["artist_names"], matches["year"]))


def read_query():
    return request.args.get("q", "")[:MAX_QUERY].strip()


def read_rows(text, limit):
    """Reads "12,45,7" from the URL into valid catalog rows, without duplicates, ignoring anything else."""
    rows = []
    for part in text.split(","):
        part = part.strip()
        # only 0-9: isdigit() also accepts characters like "²" that int() refuses
        if re.fullmatch(r"[0-9]{1,7}", part) and int(part) < len(CATALOG) and int(part) not in rows:
            rows.append(int(part))
    return rows[:limit]


# the songs of the cover wall, chosen by src/build_app_data.py to be varied in genre and in era
# (we read the rows only if the names still match, in case the catalog was rebuilt without this file)
with open(APP_DIR / "landing_songs.json", encoding="utf-8") as landing_file:
    LANDING_ROWS = [song["row"] for song in json.load(landing_file)
                    if song["row"] < len(CATALOG) and CATALOG.at[song["row"], "name"] == song["name"]]
LANDING_COVERS = 24
STARTERS = 16  # covers to start from under the search of the other pages (two rows of 8)

# For you: the songs with the most Last.fm listeners (src/build_for_you_data.py). ALS knows them well,
# so starting from them gives listening-based picks instead of the sound-only backup
with open(APP_DIR / "listener_favorites.json", encoding="utf-8") as favorites_file:
    FAVORITE_ROWS = [song["row"] for song in json.load(favorites_file)
                     if song["row"] < len(CATALOG) and CATALOG.at[song["row"], "name"] == song["name"]]
# "Dreams - 2004 Remaster" -> "Dreams": the version details are too long for the small captions
VERSION_DETAILS = re.compile(r" - .*(remaster|version|edit|mono|stereo|mix|live).*$", re.IGNORECASE)


def landing_covers():
    """The songs of the cover wall that Deezer found a cover for (we keep 24 of the 32)."""
    songs = [song for song in song_details(LANDING_ROWS) if song["cover"]][:LANDING_COVERS]
    for song in songs:
        song["name"] = VERSION_DETAILS.sub("", song["name"])
    return songs


# the decade filters of the home page: the most popular songs of each decade, one per artist
DECADES = [1960, 1970, 1980, 1990, 2000, 2010]
DECADE_SONGS = 16
# Christmas songs top the popularity of several decades, but they are a poor way to start (same list as build_app_data.py)
HOLIDAY_TITLES = re.compile(r"christmas|xmas|jingle|santa|snow|sleigh|reindeer|navidad|noel|holiday|mistletoe|"
                            r"silent night|wonderful time of the year", re.IGNORECASE)
_not_holiday = ~CATALOG["name"].str.contains(HOLIDAY_TITLES)
DECADE_ROWS = {
    decade: (CATALOG[_not_holiday & (CATALOG["year"] // 10 * 10 == decade)]
             .sort_values("popularity", ascending=False, kind="stable")
             .drop_duplicates("main_artist")
             .index[:DECADE_SONGS].tolist())
    for decade in DECADES
}

# the example on the home page, computed by the real model when the server starts
EXAMPLE_ROW = int(CATALOG.loc[(CATALOG["name"] == "Billie Jean") & (CATALOG["main_artist"] == "Michael Jackson"),
                              "popularity"].idxmax())
EXAMPLE = audio_similarity.recommend(CATALOG, SCALED, UNIT, [EXAMPLE_ROW], n=6)


def decade_covers(decade):
    songs = [song for song in song_details(DECADE_ROWS[decade]) if song["cover"]]
    for song in songs:
        song["name"] = VERSION_DETAILS.sub("", song["name"])
    return songs


def favorite_covers():
    songs = [song for song in song_details(FAVORITE_ROWS) if song["cover"]]
    for song in songs:
        song["name"] = VERSION_DETAILS.sub("", song["name"])
    return songs


def warm_up():
    """Asks Deezer for the covers of the home page when the server starts, so the first visitor doesn't wait."""
    song_details(LANDING_ROWS)
    song_details([EXAMPLE_ROW] + EXAMPLE["row"].tolist())
    for decade in DECADES:
        song_details(DECADE_ROWS[decade])
    song_details(FAVORITE_ROWS)


threading.Thread(target=warm_up, daemon=True).start()


@app.route("/")
def home():
    decade = request.args.get("decade", type=int)
    if decade not in DECADE_ROWS:
        decade = None
    covers = landing_covers()
    return render_template("home.html",
                           covers=decade_covers(decade) if decade else covers,
                           decades=DECADES, decade=decade,
                           # 3 different covers for each of the 3 ways to use the app
                           collages=[covers[0:3], covers[3:6], covers[6:9]],
                           example=song_details([EXAMPLE_ROW])[0],
                           example_songs=song_details(EXAMPLE["row"].tolist(), because=EXAMPLE["because"].tolist()))


@app.route("/more-like-this")
def more_like_this():
    query = read_query()
    chosen = read_rows(request.args.get("song", ""), limit=1)

    matches, chosen_song, recommendations = [], None, []
    if chosen:
        chosen_song = song_details(chosen)[0]
        result = audio_similarity.recommend(CATALOG, SCALED, UNIT, chosen, n=N_RECOMMENDATIONS)
        recommendations = song_details(result["row"].tolist(), because=result["because"].tolist())
    elif len(query) >= 2:
        matches = search(query.lower())

    return render_template("more_like_this.html", query=query, matches=matches, starters=landing_covers()[:STARTERS],
                           profile=sound_profile(chosen[0]) if chosen else [],
                           chosen=chosen_song, recommendations=recommendations)


@app.route("/instant-start")
def instant_start():
    query = read_query()
    decade = request.args.get("decade", type=int)
    decade = decade if decade in DECADE_ROWS else None
    picked = read_rows(request.args.get("songs", ""), limit=SONGS_TO_START)

    matches, recommendations, spread_warning = [], [], False
    if len(picked) < SONGS_TO_START and len(query) >= 2:
        matches = [song for song in search(query.lower()) if song["row"] not in picked]
    if len(picked) == SONGS_TO_START:
        spread_warning = audio_similarity.profile_spread(SCALED, picked) < SPREAD_WARNING
        result = audio_similarity.recommend(CATALOG, SCALED, UNIT, picked, n=N_RECOMMENDATIONS)
        recommendations = song_details(result["row"].tolist(), because=result["because"].tolist())

    return render_template("instant_start.html", query=query, matches=matches, picked=song_details(picked),
                           starters=[song for song in (decade_covers(decade) if decade else landing_covers())
                                     if song["row"] not in picked][:STARTERS],
                           decades=DECADES, decade=decade,
                           songs_to_start=SONGS_TO_START, spread_warning=spread_warning,
                           recommendations=recommendations)


@app.route("/for-you", endpoint="for_you")
def for_you_page():
    query = read_query()
    picked = read_rows(request.args.get("songs", ""), limit=SONGS_TO_START)

    matches, recommendations, uses_listens = [], [], True
    if len(picked) < SONGS_TO_START and len(query) >= 2:
        matches = [song for song in search(query.lower()) if song["row"] not in picked]
    if len(picked) == SONGS_TO_START:
        # 16: at most 6 from the visitor's artists (2 each), so the discoveries fill a row too
        rows, reasons, uses_listens = FOR_YOU.recommend(picked, n=2 * N_RECOMMENDATIONS)
        recommendations = song_details(rows, because=reasons)

    # two rows: more from the artists the visitor picked, then the discoveries (listens or sound)
    same_artist = [song for song in recommendations if song["because"].startswith("More from")]
    discoveries = [song for song in recommendations if not song["because"].startswith("More from")]
    return render_template("for_you.html", query=query, matches=matches, picked=song_details(picked),
                           starters=[song for song in favorite_covers() if song["row"] not in picked][:STARTERS],
                           songs_to_start=SONGS_TO_START, uses_listens=uses_listens,
                           recommendations=recommendations, same_artist=same_artist, discoveries=discoveries)


# the 8 groups shown first on the mood page: sad, dance, jazz, rap, cheerful, melancholic, rock and quiet,
# so a visitor sees the range of moods before opening the 25
MOOD_STARTERS = [18, 15, 1, 17, 4, 23, 12, 8]


def read_group():
    """Reads ?group= from the URL: a group number from 0 to 24, or None for anything else."""
    group = request.args.get("group", type=int)
    return group if group is not None and 0 <= group < len(MOOD.names) else None


@app.route("/mood")
def mood():
    """Mood search: a mood in English words (?q=), or one of the 25 sound groups (?group=)."""
    query = read_query()
    group = None if query else read_group()
    show_all = request.args.get("groups") == "all"

    rows = []
    if query:
        # group is None when the words are too far from every group name (the page then says so)
        group, _, rows = MOOD.search(query, n=N_RECOMMENDATIONS)
    elif group is not None:
        rows = MOOD.songs_of(group, N_RECOMMENDATIONS)

    shown_groups = range(len(MOOD.names)) if show_all else MOOD_STARTERS
    return render_template("mood.html", query=query, group=group,
                           group_name=MOOD.names[group] if group is not None else None,
                           songs=song_details(rows),
                           groups=[(number, MOOD.names[number]) for number in shown_groups],
                           show_all=show_all, total_groups=len(MOOD.names))


@app.route("/api/search")
def api_search():
    """Live suggestions while the visitor types (used by static/js/app.js)."""
    query = read_query()
    return jsonify(list(search(query.lower())) if len(query) >= 2 else [])


@app.route("/health")
def health():
    """For Render and tests/check_live.py: answers as soon as the app is loaded, without calling Deezer."""
    return "ok", 200, {"Content-Type": "text/plain"}


@app.errorhandler(HTTPException)
def http_error(error):
    """404, 405...: the same page as the rest of the app instead of the default one."""
    if error.code == 404:
        return render_template("error.html", title="Page not found", message="This page doesn't exist."), 404
    return render_template("error.html", title=error.name, message="This request can't be answered."), error.code


@app.errorhandler(Exception)
def server_error(error):
    """Any unexpected error: the visitor gets a short message with a code, the logs get the full error with that code."""
    error_id = secrets.token_hex(3)
    app.logger.error("Error %s on %s", error_id, request.full_path, exc_info=error)
    return render_template("error.html", title="Something went wrong",
                           message=f"Please try again in a moment. Error {error_id}"), 500
