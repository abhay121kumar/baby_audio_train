"""Canonical token normalization (Rule I15)."""
import pytest

from core.domain.tokens import normalize_token


@pytest.mark.parametrize("raw,expected", [
    (" A. ", "a"),
    ("A", "a"),
    ("a", "a"),
    ("Apple!", "apple"),
    ("ba", "ba"),
    ("  C  ", "c"),
    ("E?", "e"),
])
def test_normalize(raw, expected):
    assert normalize_token(raw) == expected
