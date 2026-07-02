"""Consonant probe pure logic (scripts/consonant_probe): verdict thresholds + score (incl. drop-C0 slicing).
No mic/DB; uses a fake DTW so the math is checkable by hand. Needs numpy (venv)."""
import pathlib
import sys

import numpy as np
import pytest

SCRIPTS = pathlib.Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from consonant_probe import accuracy, confusion, probe_verdict, score  # noqa: E402


def test_verdict_thresholds():
    assert probe_verdict(0.95).startswith("PASS")
    assert probe_verdict(0.90).startswith("PASS")
    assert probe_verdict(0.80).startswith("SOFT-FAIL")
    assert probe_verdict(0.70).startswith("SOFT-FAIL")
    assert probe_verdict(0.69).startswith("HARD-FAIL")
    assert probe_verdict(0.0).startswith("HARD-FAIL")


def _dtw(a, b):
    # fake DTW = abs difference of the summed features (dim-agnostic, so slicing changes the value)
    return float(abs(a.sum() - b.sum()))


def test_score_picks_nearest_and_sorts():
    q = np.ones((1, 26), dtype="float32") * 1.0          # sum = 26
    m = np.ones((1, 26), dtype="float32") * 1.0          # identical -> dist 0
    n = np.ones((1, 26), dtype="float32") * 2.0          # sum 52 -> dist 26
    sc = score(q, {"m": [m], "n": [n]}, _dtw, drop_c0=False)
    assert sc[0][0] == "m" and sc[0][1] == 0.0
    assert sc[1][0] == "n"


def test_drop_c0_actually_removes_two_columns():
    # template that matches q EXCEPT in C0 (col 0) and dC0 (col 13); full-26 sees a diff, drop-C0 sees none
    q = np.zeros((1, 26), dtype="float32")
    t = np.zeros((1, 26), dtype="float32")
    t[0, 0] = 100.0   # huge C0 difference
    t[0, 13] = 50.0   # huge dC0 difference
    full = score(q, {"x": [t]}, _dtw, drop_c0=False)[0][1]
    dropped = score(q, {"x": [t]}, _dtw, drop_c0=True)[0][1]
    assert full == pytest.approx(150.0)     # 26-dim sees the energy diff
    assert dropped == pytest.approx(0.0)    # 24-dim drops C0+dC0 -> identical


def test_accuracy_and_confusion():
    trials = [("m", "m"), ("m", "n"), ("s", "s"), ("f", "f")]
    assert accuracy(trials) == 0.75
    cm = confusion(trials)
    assert cm["m"] == {"m": 1, "n": 1}
    assert cm["s"] == {"s": 1}
