"""Hybrid forgetting: time decay + interference decay (LLD §10.2, RGS §9, Rule 22).

Pure functions; elapsed time (dt_ms) is passed in by the caller (IClock injected upstream).
"""
from __future__ import annotations

import math


def time_decay(mastery: float, dt_ms: int, lambda_time: float) -> float:
    """Slow exponential decay of unused skills: M·exp(−λ_t·Δt)."""
    if dt_ms <= 0:
        return mastery
    return mastery * math.exp(-lambda_time * dt_ms)


def interference_decay(
    mastery: float,
    neighbors: list[tuple[str, float]],
    lambda_interference: float,
) -> float:
    """Similar-sound interference (e.g. A↔E). neighbors = [(token, confusion_weight), ...]."""
    penalty = lambda_interference * sum(weight for _, weight in neighbors)
    return max(0.0, mastery - penalty)


def forgetting_within_bounds(
    learning_rate: float,
    forgetting_rate: float,
    ratio_max: float,
) -> bool:
    """Rule 22 guard: forgetting must be ≤ learning/5 (ratio_max defaults to 0.2)."""
    return forgetting_rate <= learning_rate * ratio_max


def apply_forgetting(
    mastery: float,
    dt_ms: int,
    neighbors: list[tuple[str, float]],
    lambda_time: float,
    lambda_interference: float,
) -> float:
    """Combine time + interference decay. Result clamped to [0, 1]."""
    m = time_decay(mastery, dt_ms, lambda_time)
    m = interference_decay(m, neighbors, lambda_interference)
    return min(1.0, max(0.0, m))
