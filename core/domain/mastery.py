"""Mastery EMA + adaptive learning weight (LLD §10.1, RGS §6/§8).

Pure functions. `cfg` is injected; nothing reads a clock or does IO here.
"""
from __future__ import annotations

from config import LearningConfig
from core.enums import ErrorSeverity

_SEVERITY_WEIGHT: dict[ErrorSeverity, float] = {
    ErrorSeverity.MINOR: 0.0,
    ErrorSeverity.MODERATE: 0.5,
    ErrorSeverity.SEVERE: 1.0,
}


def adaptive_alpha(confidence: float, severity: ErrorSeverity, cfg: LearningConfig) -> float:
    """Adaptive learning weight, clamped to [alpha_min, alpha_max] (RGS §8: 0.1 ≤ w ≤ 0.5)."""
    raw = cfg.alpha_base + cfg.k_conf * confidence + cfg.k_sev * _SEVERITY_WEIGHT[severity]
    return min(cfg.alpha_max, max(cfg.alpha_min, raw))


def ema_update(old: float, x: float, alpha: float) -> float:
    """M_new = α·X + (1−α)·M_old (RGS §6)."""
    return alpha * x + (1.0 - alpha) * old


def mastery_update(
    old: float,
    success: bool,
    confidence: float,
    severity: ErrorSeverity,
    cfg: LearningConfig,
) -> tuple[float, float]:
    """Return (new_mastery, alpha_used). X = 1 on success else 0."""
    alpha = adaptive_alpha(confidence, severity, cfg)
    x = 1.0 if success else 0.0
    return ema_update(old, x, alpha), alpha
