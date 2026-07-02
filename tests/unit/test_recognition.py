"""Shared recognition producer (core.domain.recognition) — the single source of truth (Rule 8).

Pure logic, exercised with a fake matcher (deterministic distances), so this proves the
winner / accept / margin / close-call decision without audio or numpy.
"""
from core.domain.recognition import (
    DEFAULT_CLOSE_MARGIN,
    DEFAULT_REJECT_DISTANCE,
    RecognitionResult,
    recognize,
)


class FakeMatcher:
    """distance(query, template_blob) -> a number keyed by the template blob itself."""

    def distance(self, query, b):
        return float(b)            # template blobs ARE the distances, for deterministic tests


def _enrolled(table):
    # token -> list of "blobs" that the FakeMatcher reads as distances
    return {tok: [d for d in dists] for tok, dists in table.items()}


def test_winner_is_min_distance_token():
    r = recognize(b"q", _enrolled({"a": [12.0, 14.0], "m": [22.0], "o": [16.0]}), FakeMatcher())
    assert r.best_token == "a"
    assert r.best_distance == 12.0
    assert r.scores == (("a", 12.0), ("o", 16.0), ("m", 22.0))
    assert r.accepted is True
    assert r.close_call is False


def test_per_token_min_is_used():
    # token 'm' has a great template (10) among bad ones -> its score is the min (10)
    r = recognize(b"q", _enrolled({"a": [12.0], "m": [30.0, 10.0, 40.0]}), FakeMatcher())
    assert r.best_token == "m"
    assert r.best_distance == 10.0


def test_reject_when_all_too_far():
    r = recognize(b"q", _enrolled({"a": [56.0], "o": [62.0], "m": [77.0]}), FakeMatcher())
    assert r.best_token == "a"        # still ranks them
    assert r.accepted is False        # ...but nothing is trustworthy
    assert r.best_distance == 56.0


def test_reject_boundary_is_inclusive():
    at = recognize(b"q", _enrolled({"a": [DEFAULT_REJECT_DISTANCE]}), FakeMatcher())
    over = recognize(b"q", _enrolled({"a": [DEFAULT_REJECT_DISTANCE + 0.1]}), FakeMatcher())
    assert at.accepted is True        # == threshold accepts (best <= reject_distance)
    assert over.accepted is False


def test_close_call_flagged_on_thin_margin():
    r = recognize(b"q", _enrolled({"a": [12.0], "o": [12.0 + DEFAULT_CLOSE_MARGIN / 2]}), FakeMatcher())
    assert r.close_call is True
    assert r.margin < DEFAULT_CLOSE_MARGIN


def test_not_close_when_margin_wide():
    r = recognize(b"q", _enrolled({"a": [12.0], "o": [20.0]}), FakeMatcher())
    assert r.close_call is False


def test_single_token_has_infinite_margin():
    r = recognize(b"q", _enrolled({"a": [12.0]}), FakeMatcher())
    assert r.margin == float("inf")
    assert r.close_call is False


def test_empty_templates_token_skipped():
    r = recognize(b"q", {"a": [], "m": [9.0]}, FakeMatcher())
    assert r.best_token == "m"


def test_no_templates_returns_empty_result():
    r = recognize(b"q", {}, FakeMatcher())
    assert isinstance(r, RecognitionResult)
    assert r.best_token is None
    assert r.scores == ()
    assert r.accepted is False


def test_custom_thresholds_respected():
    r = recognize(b"q", _enrolled({"a": [20.0], "o": [20.5]}), FakeMatcher(),
                  reject_distance=10.0, close_margin=1.0)
    assert r.accepted is False        # 20 > 10
    assert r.close_call is True       # margin 0.5 < 1.0
