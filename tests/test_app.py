"""The Flask pages, with the real app data (app/ is on GitHub) and Deezer replaced by a fake."""
import pytest

from src import deezer

KNOWN = "34025,31712,14506"   # Reckoner, Hyperballad, Teardrop: all in the Last.fm listens
UNKNOWN = "0,1,2"             # three 1920s songs nobody played on Last.fm
TWO_KNOWN = "34025,31712,0"   # two known songs and one unknown


@pytest.fixture(scope="module")
def client():
    # Deezer "doesn't answer" for any song: the pages must still work, with the default cover
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(deezer, "search_tracks", lambda songs: [deezer.UNAVAILABLE] * len(songs))
        from app.server import app
        app.config["TESTING"] = True
        yield app.test_client()


@pytest.mark.parametrize("url", [
    "/", "/more-like-this", "/instant-start", "/for-you",
    "/more-like-this?q=radiohead", "/more-like-this?song=34025",
    f"/instant-start?songs={KNOWN}", f"/for-you?songs={KNOWN}", f"/for-you?songs={TWO_KNOWN}", f"/for-you?songs={UNKNOWN}",
])
def test_every_page_answers(client, url):
    assert client.get(url).status_code == 200


@pytest.mark.parametrize("url", ["/mood", "/genre", "/insights", "/no-such-page"])
def test_removed_pages_are_not_found(client, url):
    assert client.get(url).status_code == 404


def test_for_you_says_when_it_cannot_use_the_listens(client):
    assert b"Played by people who listen to your songs" in client.get(f"/for-you?songs={KNOWN}").data
    assert b"None of your songs are in our listening data yet" in client.get(f"/for-you?songs={UNKNOWN}").data
    # one known song is enough to use the listens, so no message
    two_known = client.get(f"/for-you?songs={TWO_KNOWN}").data
    assert b"Played by people who listen to your songs" in two_known
    assert b"None of your songs" not in two_known


def test_bad_song_numbers_in_the_url_are_ignored(client):
    assert client.get("/for-you?songs=abc,99999999,-4,,34025").status_code == 200
    assert client.get("/more-like-this?song=99999999").status_code == 200


def test_live_search(client):
    assert client.get("/api/search?q=a").get_json() == []       # too short
    songs = client.get("/api/search?q=radiohead").get_json()
    assert songs and {"row", "name", "artists", "year"} <= set(songs[0])
