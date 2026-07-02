"""Mastery EMA + adaptive weight (RGS §6/§8)."""
import pytest

from config import LearningConfig
from core.domain.mastery import adaptive_alpha, ema_update, mastery_update
from core.enums import ErrorSeverity

CFG = LearningConfig()


def test_ema_basic():
    assert ema_update(0.0, 1.0, 0.5) == pytest.approx(0.5)
    assert ema_update(1.0, 0.0, 0.5) == pytest.approx(0.5)
    assert ema_update(0.4, 1.0, 0.0) == pytest.approx(0.4)  # alpha=0 → unchanged


@pytest.mark.parametrize("confidence", [0.0, 0.25, 0.5, 0.75, 1.0])
@pytest.mark.parametrize("severity", list(ErrorSeverity))
def test_alpha_within_rgs_bounds(confidence, severity):
    a = adaptive_alpha(confidence, severity, CFG)
    assert CFG.alpha_min <= a <= CFG.alpha_max          # RGS §8: 0.1 ≤ w ≤ 0.5
    assert 0.1 <= a <= 0.5


def test_success_increases_failure_decreases():
    up, _ = mastery_update(0.5, True, 0.9, ErrorSeverity.MINOR, CFG)
    down, _ = mastery_update(0.5, False, 0.9, ErrorSeverity.SEVERE, CFG)
    assert up > 0.5
    assert down < 0.5


def test_severity_increases_alpha():
    a_minor = adaptive_alpha(0.5, ErrorSeverity.MINOR, CFG)
    a_severe = adaptive_alpha(0.5, ErrorSeverity.SEVERE, CFG)
    assert a_severe > a_minor
