"""Grammar-constrained letter mapping (alphabet mode)."""
import pytest

from core.domain.letters import map_to_letter


@pytest.mark.parametrize("text,expected", [
    ("a", "a"), ("A", "a"), ("ay", "a"), ("Eh", "a"),
    ("bee", "b"), ("be", "b"), ("see", "c"), ("sea", "c"),
    ("dee", "d"), ("em", "m"), ("en", "n"), ("oh", "o"),
    ("why", "y"), ("double u", "w"), ("el", "l"), ("you", "u"),
])
def test_maps_letter_names(text, expected):
    assert map_to_letter(text) == expected


@pytest.mark.parametrize("text", ["thank you", "all of you", "hello there", "", "thanks"])
def test_rejects_non_letters_and_phrases(text):
    assert map_to_letter(text) is None
