"""Hybrid forgetting (RGS §9) + Rule 22 bound."""
import pytest

from core.domain.forgetting import (
    apply_forgetting,
    forgetting_within_bounds,
    interference_decay,
    time_decay,
)


def test_time_decay_reduces_over_time():
    m = time_decay(1.0, 10_000, 1.0e-4)
    assert 0.0 < m < 1.0


def test_time_decay_zero_dt_no_change():
    assert time_decay(0.8, 0, 1.0e-4) == 0.8
    assert time_decay(0.8, -5, 1.0e-4) == 0.8


def test_interference_decay_penalizes_neighbors():
    assert interference_decay(0.8, [("E", 0.5)], 0.1) == pytest.approx(0.75)
    assert interference_decay(0.05, [("E", 1.0)], 0.1) == 0.0   # clamped at 0


def test_rule22_forgetting_slower_than_learning():
    # forgetting must be ≤ learning/5  (ratio_max = 0.2)
    assert forgetting_within_bounds(0.5, 0.10, 0.2) is True     # exactly learning/5
    assert forgetting_within_bounds(0.5, 0.09, 0.2) is True
    assert forgetting_within_bounds(0.5, 0.11, 0.2) is False    # too fast → violates Rule 22


def test_apply_forgetting_clamped():
    m = apply_forgetting(1.0, 1000, [("E", 0.2)], 1.0e-4, 0.05)
    assert 0.0 <= m <= 1.0
