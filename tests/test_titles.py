import pytest

from src.build_app_data import base_title


@pytest.mark.parametrize("name, expected", [
    ("Dreams - 2004 Remaster", "dreams"),
    ("Hyperballad (Remix)", "hyperballad"),
    ("Teardrop [Live]", "teardrop"),
    ("  Reckoner ", "reckoner"),
    ("Anti-Hero", "anti-hero"),   # a dash inside a word is part of the title
])
def test_versions_of_a_song_share_one_base_title(name, expected):
    assert base_title(name) == expected
