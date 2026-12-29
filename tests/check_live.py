"""Checks the app online after a deploy, like tests/test_app.py does locally.

    python tests/check_live.py                          (the Render app)
    python tests/check_live.py http://127.0.0.1:5000    (any other address)

The first request can take about a minute: the free Render plan puts the app to sleep after 15 minutes.
"""
import sys
import time

import requests

# the same songs as tests/test_app.py
KNOWN, TWO_KNOWN, UNKNOWN = "34025,31712,14506", "34025,31712,0", "0,1,2"
LISTENS, NO_LISTENS = "Played by people who listen to your songs", "None of your songs are in our listening data yet"

# (path, expected status, text that must be on the page, text that must not be)
CHECKS = [
    ("/health", 200, "ok", None),
    ("/", 200, "VibeMatch", None),
    ("/more-like-this?song=34025", 200, None, None),
    (f"/instant-start?songs={KNOWN}", 200, None, None),
    (f"/for-you?songs={KNOWN}", 200, LISTENS, NO_LISTENS),
    (f"/for-you?songs={TWO_KNOWN}", 200, LISTENS, NO_LISTENS),
    (f"/for-you?songs={UNKNOWN}", 200, NO_LISTENS, None),
    ("/api/search?q=radiohead", 200, "Radiohead", None),
    ("/mood?q=sad songs to cry to", 200, "sad acoustic ballads", None),
    ("/mood?q=train tickets to paris", 200, "only understands English", None),
    ("/mood?group=1", 200, "calm jazz and piano instrumentals", None),
    ("/genre", 404, None, None),
    ("/insights", 404, None, None),
]


def main(base_url):
    print(f"Waking up {base_url} ...")
    try:
        requests.get(base_url + "/health", timeout=180)
    except requests.RequestException as error:
        print(f"No answer: {error}")

    failures = 0
    for path, status, must_have, must_not_have in CHECKS:
        start = time.perf_counter()
        try:
            response = requests.get(base_url + path, timeout=60)
        except requests.RequestException as error:
            failures += 1
            print(f"FAIL  {type(error).__name__} after {time.perf_counter() - start:.0f}s  {path}")
            continue
        seconds = time.perf_counter() - start
        ok = (response.status_code == status
              and (must_have is None or must_have in response.text)
              and (must_not_have is None or must_not_have not in response.text))
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {response.status_code} {seconds:5.2f}s  {path}")
    print("All checks passed" if not failures else f"{failures} check(s) failed")
    return failures


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "https://vibematch-9inh.onrender.com"))
