"""Confidence fusion + zone classification (LLD §10.3, RGS §12/§13).

Pure functions. Zone boundaries (RGS §13):
  <0.15            → NOISE
  0.15 .. 0.50     → AMBIGUOUS_SPEECH
  >0.50            → VALID_SPEECH
"""
from __future__ import annotations

from config import ConfidenceConfig
from core.enums import SignalType


def fuse_confidence(
    stt_confidence: float,
    acoustic_confidence: float,
    is_short_utterance: bool,
    cfg: ConfidenceConfig,
    acoustic_available: bool = True,
) -> float:
    """Weighted fusion; short utterances weight acoustic higher, long weight STT (RGS §12).

    When acoustic matching is NOT available (no matcher/templates yet, e.g. cold start), the
    acoustic weight would be dead and cap confidence below VALID. So fall back to full STT
    weight — STT-only must still be able to reach VALID_SPEECH.
    """
    if not acoustic_available:
        return stt_confidence
    if is_short_utterance:
        return cfg.w_stt_short * stt_confidence + cfg.w_acoustic_short * acoustic_confidence
    return cfg.w_stt_long * stt_confidence + cfg.w_acoustic_long * acoustic_confidence


def classify_signal(fusion_confidence: float, cfg: ConfidenceConfig) -> SignalType:
    """Map a fused confidence to a SignalType (Rule 58)."""
    if fusion_confidence < cfg.noise_max:
        return SignalType.NOISE
    if fusion_confidence <= cfg.ambiguous_max:
        return SignalType.AMBIGUOUS_SPEECH
    return SignalType.VALID_SPEECH
