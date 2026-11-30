"""Collects the Last.fm top tags of every artist in the cleaned catalog.

Last.fm asks API users to stay under 5 requests per second on average, so we wait
at least 0.25 s between two requests (4 per second at most). Each answer is written
to a cache file as soon as it arrives: if the script stops, running it again
continues where it was and never asks twice for the same artist.

Usage (from the project root):
    python src/collect_artist_tags.py           # collect the tags
    python src/collect_artist_tags.py --status  # show how far the collection is
"""
import ast
import json
import os
import sys
import time
from datetime import datetime

import pandas as pd
import requests
from dotenv import load_dotenv

CATALOG_PATH = "data/processed/data_clean.csv"
OUTPUT_DIR = "data/raw/lastfm-tags"
CACHE_PATH = os.path.join(OUTPUT_DIR, "artist_tags.jsonl")
LOG_PATH = os.path.join(OUTPUT_DIR, "progress.log")

API_URL = "https://ws.audioscrobbler.com/2.0/"
MIN_DELAY = 0.25          # seconds between two requests -> 4 requests per second at most
MAX_RETRIES = 5
TAGS_TO_KEEP = 20         # the top tags of an artist are enough to describe its genres
LOG_EVERY = 500

# Last.fm error codes we handle on purpose
ERROR_NOT_FOUND = 6       # the artist doesn't exist on Last.fm
ERROR_RATE_LIMIT = 29     # we went too fast


def log(message):
    """Prints a message and adds it to the progress log with the time."""
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as file:
        file.write(line + "\n")


def catalog_artists():
    """Returns the list of distinct artists of the cleaned catalog."""
    catalog = pd.read_csv(CATALOG_PATH, usecols=["artists"])
    # artists is stored as text that looks like a list, so we turn it into a real list first
    artists = catalog["artists"].apply(ast.literal_eval).explode().dropna()
    return sorted(artists.unique())


def read_cache():
    """Returns the cached answer of each artist (if an artist appears twice, the last answer wins)."""
    if not os.path.exists(CACHE_PATH):
        return {}
    answers = {}
    with open(CACHE_PATH, encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            answers[row["artist"]] = row
    return answers


def cached_artists():
    """Returns the artists we don't need to ask again: answered, or not found on Last.fm.
    Artists that failed for another reason (network, server) are asked again."""
    return {artist for artist, row in read_cache().items() if row["error"] in (None, "not found")}


def fetch_tags(session, artist, api_key):
    """Asks Last.fm for the top tags of one artist. Returns (tags, error)."""
    params = {"method": "artist.gettoptags", "artist": artist, "api_key": api_key,
              "autocorrect": 1, "format": "json"}
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = session.get(API_URL, params=params, timeout=20)
            data = response.json()
        except (requests.RequestException, ValueError) as error:
            # network problem or an answer that is not JSON: we wait longer at each attempt
            time.sleep(5 * attempt)
            last_error = str(error)
            continue

        if "error" in data:
            if data["error"] == ERROR_NOT_FOUND:
                return [], "not found"
            if data["error"] == ERROR_RATE_LIMIT:
                log("Rate limit reached, waiting 60 s")
                time.sleep(60)
                last_error = "rate limit"
                continue
            return [], f"error {data['error']}: {data.get('message', '')}"

        tags = data.get("toptags", {}).get("tag", [])
        # we keep the name and the weight (count, from 0 to 100) of the top tags
        return [{"name": tag["name"], "count": int(tag["count"])} for tag in tags[:TAGS_TO_KEEP]], None

    return [], f"failed after {MAX_RETRIES} attempts ({last_error})"


def collect():
    load_dotenv()
    api_key = os.getenv("LASTFM_API_KEY")
    if not api_key:
        sys.exit("LASTFM_API_KEY is missing: add it to the .env file at the root of the project.")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    artists = catalog_artists()
    done = cached_artists()
    to_do = [artist for artist in artists if artist not in done]
    log(f"Start: {len(artists)} artists in the catalog, {len(done)} already cached, {len(to_do)} to collect")

    session = requests.Session()
    session.headers["User-Agent"] = "VibeMatch/0.1 (student project)"
    last_request = 0.0

    with open(CACHE_PATH, "a", encoding="utf-8") as cache:
        for number, artist in enumerate(to_do, start=1):
            # we wait so that two requests are always at least MIN_DELAY apart
            wait = MIN_DELAY - (time.time() - last_request)
            if wait > 0:
                time.sleep(wait)
            last_request = time.time()

            tags, error = fetch_tags(session, artist, api_key)
            cache.write(json.dumps({"artist": artist, "tags": tags, "error": error}, ensure_ascii=False) + "\n")
            cache.flush()

            if number % LOG_EVERY == 0:
                log(f"{len(done) + number}/{len(artists)} artists done")

    log("DONE")
    show_status()


def show_status():
    """Prints how many artists are collected, with tags, without tags and with errors."""
    if not os.path.exists(CACHE_PATH):
        print("No cache file yet: the collection has not started.")
        return
    rows = list(read_cache().values())
    total = len(catalog_artists())
    with_tags = sum(1 for row in rows if row["tags"])
    not_found = sum(1 for row in rows if row["error"] == "not found")
    other_errors = sum(1 for row in rows if row["error"] and row["error"] != "not found")
    finished = os.path.exists(LOG_PATH) and open(LOG_PATH, encoding="utf-8").read().rstrip().endswith("DONE")

    print(f"Collection finished: {'yes' if finished else 'no'}")
    print(f"Artists collected: {len(rows)} / {total}")
    print(f"With tags: {with_tags} ({with_tags / len(rows):.1%})")
    print(f"Without tags (found but untagged): {len(rows) - with_tags - not_found - other_errors}")
    print(f"Not found on Last.fm: {not_found}")
    print(f"Other errors (asked again at the next run): {other_errors}")


if __name__ == "__main__":
    if "--status" in sys.argv:
        show_status()
    else:
        collect()
