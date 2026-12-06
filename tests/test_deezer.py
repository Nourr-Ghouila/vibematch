import pytest
import requests

from src import deezer

TRACK = {"artist": {"name": "Radiohead"}, "album": {"cover_medium": "cover.jpg", "cover_big": "big.jpg"},
         "preview": "", "link": "deezer.com/1"}


class FakeResponse:
    def __init__(self, answer):
        self.answer = answer

    def raise_for_status(self):
        pass

    def json(self):
        return self.answer


class FakeSession:
    """Answers the searches one after the other, without any network call."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.queries = []

    def get(self, url, params, timeout):
        self.queries.append(params["q"])
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return FakeResponse(answer)


def test_found_with_the_exact_search():
    session = FakeSession({"data": [TRACK]})

    found = deezer.search_track("Reckoner", "Radiohead", session)

    # an empty preview becomes None, so the page shows no play button
    assert found == {"cover": "cover.jpg", "cover_big": "big.jpg", "preview": None, "link": "deezer.com/1"}
    assert session.queries == ['artist:"Radiohead" track:"Reckoner"']


def test_free_search_only_keeps_the_same_artist():
    other_artist = {**TRACK, "artist": {"name": "Someone Else"}}
    assert deezer.search_track("Reckoner", "Radiohead", FakeSession({"data": []}, {"data": [other_artist]})) is None
    assert deezer.search_track("Reckoner", "Radiohead", FakeSession({"data": []}, {"data": [TRACK]}))["cover"] == "cover.jpg"


def test_deezer_down_or_too_slow():
    with pytest.raises(deezer.DeezerUnavailable):
        deezer.search_track("Reckoner", "Radiohead", FakeSession(requests.Timeout("too slow")))
    with pytest.raises(deezer.DeezerUnavailable):
        deezer.search_track("Reckoner", "Radiohead", FakeSession({"error": {"code": 800, "message": "no data"}}))


def test_several_songs_keep_their_order_and_mark_the_failures(monkeypatch):
    def fake_search_track(title, artist, session):
        if title == "down":
            raise deezer.DeezerUnavailable("no answer")
        return {"cover": title}
    monkeypatch.setattr(deezer, "search_track", fake_search_track)

    found = deezer.search_tracks([("a", "x"), ("down", "y"), ("c", "z")])

    assert found == [{"cover": "a"}, deezer.UNAVAILABLE, {"cover": "c"}]
