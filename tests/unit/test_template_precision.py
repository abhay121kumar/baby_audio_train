"""Template-precision analyzer (scripts/analyze_templates.template_precision) — pure logic.

precision = nearest_other_token_distance - same_token_mean; negative => attractor (closer to a rival
class than to its own siblings). Fake distance = |byte difference|, so the math is checkable by hand.
"""
import pathlib
import sys

SCRIPTS = pathlib.Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from analyze_templates import template_precision  # noqa: E402


def _dist(a, b):
    return float(abs(a[0] - b[0]))


def test_precision_flags_attractor_and_sorts_worst_first():
    by_token = {
        "i": [("normal", bytes([10])), ("low", bytes([12])), ("loud", bytes([40]))],  # loud far from own I
        "a": [("normal", bytes([42])), ("low", bytes([44]))],                          # A sits next to I:loud
    }
    rows = template_precision(by_token, _dist)
    by_key = {(r["token"], r["role"]): r for r in rows}
    iloud = by_key[("i", "loud")]
    # same_mean = mean(|40-10|, |40-12|) = mean(30, 28) = 29.0 ; nearest_other = min(|40-42|, |40-44|) = 2.0
    assert iloud["same_mean"] == 29.0
    assert iloud["nearest_other"] == 2.0
    assert iloud["precision"] == -27.0                 # negative => dangerous attractor
    assert rows[0] == iloud                            # most-negative precision sorts first


def test_healthy_template_has_positive_precision():
    by_token = {
        "i": [("normal", bytes([10])), ("low", bytes([12]))],   # tight I cluster
        "o": [("normal", bytes([90])), ("low", bytes([92]))],   # far away
    }
    rows = template_precision(by_token, _dist)
    assert all(r["precision"] > 0 for r in rows)        # well-separated -> all positive
