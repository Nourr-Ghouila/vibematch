"""Finds the cover and the 30-second preview of a song with the public Deezer API (no key needed).

This module only talks to Deezer. The app keeps the answers in memory (app/server.py), so the
same song is never asked twice while its preview link is still valid.
"""
import time
from concurrent.futures import ThreadPoolExecutor

import requests

SEARCH_URL = "https://api.deezer.com/search"
TIMEOUT = 5  # seconds: after that we show the default cover instead of waiting
WORKERS = 6  # songs asked at the same time; Deezer allows 50 requests every 5 seconds
QUOTA_ERROR = 4  # the code Deezer sends when we go above its limit
RETRIES = 2

# returned instead of a song when Deezer couldn't answer (network problem, too many requests):
# unlike None ("Deezer doesn't have this song"), the app must not keep it and should ask again later
UNAVAILABLE = "unavailable"


class DeezerUnavailable(Exception):
    """Deezer didn't answer, so we don't know if it has the song."""


def _ask(session, query):
    """Sends one search to Deezer and returns the list of tracks it found."""
    for attempt in range(RETRIES + 1):
        try:
            response = session.get(SEARCH_URL, params={"q": query, "limit": 5}, timeout=TIMEOUT)
            response.raise_for_status()
            answer = response.json()
        except (requests.RequestException, ValueError) as error:
            raise DeezerUnavailable(str(error)) from error
        error = answer.get("error")
        if not error:
            return answer.get("data", [])
        # too many requests: we wait a second and try again
        if error.get("code") == QUOTA_ERROR and attempt < RETRIES:
            time.sleep(1)
            continue
        raise DeezerUnavailable(error.get("message", "Deezer error"))
    return []


def _same_artist(track, artist):
    """True if the Deezer artist looks like ours ("Beyoncé" vs "Beyonce" is not handled, we keep it simple)."""
    deezer_artist = track.get("artist", {}).get("name", "").lower()
    artist = artist.lower()
    return bool(deezer_artist) and (artist in deezer_artist or deezer_artist in artist)


def search_track(title, artist, session=None):
    """Returns {"cover", "preview", "link"} for the song, or None if Deezer doesn't find it.

    We first ask with the exact fields (artist:"..." track:"..."), then with a free search,
    and we only accept a free-search result if the artist matches, to avoid a wrong cover.
    Raises DeezerUnavailable if Deezer doesn't answer.
    """
    session = session or requests.Session()
    tracks = _ask(session, f'artist:"{artist}" track:"{title}"')
    if not tracks:
        tracks = [track for track in _ask(session, f"{artist} {title}") if _same_artist(track, artist)]
    if not tracks:
        return None

    track = tracks[0]
    return {
        # 250 px for the grids, 500 px for the one big cover of More like this
        "cover": track.get("album", {}).get("cover_medium") or track.get("album", {}).get("cover_big") or None,
        "cover_big": track.get("album", {}).get("cover_big") or None,
        "preview": track.get("preview") or None,   # some tracks have no preview: an empty text becomes None
        "link": track.get("link") or None,
    }


def search_tracks(songs):
    """Looks up several (title, artist) pairs at the same time and returns the results in the same order.

    One request takes about half a second, so 9 songs one after the other would take 5 seconds;
    asked together, they take about the time of the slowest one. A song Deezer couldn't answer
    for is UNAVAILABLE.
    """
    def lookup(song, session):
        try:
            return search_track(song[0], song[1], session)
        except DeezerUnavailable:
            return UNAVAILABLE

    with requests.Session() as session, ThreadPoolExecutor(max_workers=WORKERS) as pool:
        return list(pool.map(lambda song: lookup(song, session), songs))
