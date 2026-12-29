"""The Flask pages, with the real app data (app/ is on GitHub) and Deezer replaced by a fake."""
import re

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
    "/mood", "/mood?q=sad songs to cry to", "/mood?group=1", "/mood?groups=all", "/mood?group=99", "/mood?group=abc",
])
def test_every_page_answers(client, url):
    assert client.get(url).status_code == 200


@pytest.mark.parametrize("url", ["/genre", "/insights", "/no-such-page"])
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
    assert client.get("/for-you?songs=abc,99999999,-4,,%C2%B2,34025").status_code == 200
    assert client.get("/more-like-this?song=99999999").status_code == 200


def test_live_search(client):
    assert client.get("/api/search?q=a").get_json() == []       # too short
    songs = client.get("/api/search?q=radiohead").get_json()
    assert songs and {"row", "name", "artists", "year"} <= set(songs[0])


def test_the_footer_says_which_model_runs(client):
    import json
    info = json.load(open("app/model_info.json", encoding="utf-8"))
    assert info["als"]["factors"] == 64 and info["hybrid"]["weight"] == 0.25
    assert b"Model trained on Last.fm listens from 2005 to 2009" in client.get("/").data


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200 and response.data == b"ok"


def test_not_found_page(client):
    response = client.get("/no-such-page")
    assert b"Page not found" in response.data and b"Back to the home page" in response.data


def test_an_unexpected_error_shows_a_short_message_and_logs_its_code(client, monkeypatch, caplog):
    from app import server

    def broken(*args, **kwargs):
        raise RuntimeError("something broke")
    monkeypatch.setattr(server.FOR_YOU, "recommend", broken)

    response = client.get(f"/for-you?songs={KNOWN}")

    assert response.status_code == 500
    error_id = re.search(rb"Error ([0-9a-f]{6})", response.data).group(1).decode()
    assert b"something broke" not in response.data       # the visitor never sees the details
    assert f"Error {error_id}" in caplog.text and "something broke" in caplog.text


def test_very_long_searches_are_cut(client, monkeypatch):
    from app import server
    searched = []
    monkeypatch.setattr(server, "search", lambda text: searched.append(text) or ())

    assert client.get("/api/search?q=" + "a" * 10_000).status_code == 200
    assert len(searched[0]) == server.MAX_QUERY


def test_other_http_errors_use_the_app_page(client):
    response = client.post("/for-you")
    assert response.status_code == 405 and b"Back to the home page" in response.data


def test_reason_tags_are_short():
    from app.server import reason_tags
    assert reason_tags("Both very danceable and loud, but more live") == ["danceable", "loud", "more live"]
    assert reason_tags("Similar overall profile, but calmer") == ["similar", "calmer"]
    assert reason_tags("Played by people who listen to your songs") == ["Fans also play"]
    assert reason_tags("More from Björk") == ["More from Björk"]


@pytest.mark.parametrize("url", ["/?decade=1980", "/?decade=1234", "/more-like-this?song=11283", "/instant-start?songs=34025"])
def test_design_pages(client, url):
    page = client.get(url)
    assert page.status_code == 200


def test_home_shows_the_real_example_and_the_decades(client):
    page = client.get("/?decade=1980").data
    assert b"Because you like" in page and b"Billie Jean" in page
    assert b'aria-current="true">80s' in page
