"""Randomized invariant tests for domain math (deterministic seeds, no Hypothesis dep)."""
import random

from config import LearningConfig
from core.domain.forgetting import apply_forgetting
from core.domain.mastery import mastery_update
from core.enums import ErrorSeverity

CFG = LearningConfig()


def test_ema_stays_in_unit_interval():
    rng = random.Random(42)
    m = rng.random()
    for _ in range(2000):
        success = rng.random() < 0.5
        conf = rng.random()
        sev = rng.choice(list(ErrorSeverity))
        m, _ = mastery_update(m, success, conf, sev, CFG)
        assert 0.0 <= m <= 1.0


def test_repeated_success_is_monotonic_nondecreasing():
    m, prev = 0.0, 0.0
    for _ in range(100):
        m, _ = mastery_update(m, True, 0.9, ErrorSeverity.MINOR, CFG)
        assert m >= prev - 1e-12
        prev = m


def test_repeated_failure_is_monotonic_nonincreasing():
    m, prev = 1.0, 1.0
    for _ in range(100):
        m, _ = mastery_update(m, False, 0.9, ErrorSeverity.SEVERE, CFG)
        assert m <= prev + 1e-12
        prev = m


def test_forgetting_never_escapes_unit_interval():
    rng = random.Random(7)
    for _ in range(2000):
        m = apply_forgetting(
            rng.random(),
            rng.randint(0, 10_000_000),
            [("E", rng.random())],
            lambda_time=1e-6,
            lambda_interference=0.1,
        )
        assert 0.0 <= m <= 1.0
