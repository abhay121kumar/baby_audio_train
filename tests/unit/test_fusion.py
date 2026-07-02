"""Confidence fusion + zone classification (RGS §12/§13)."""
from config import ConfidenceConfig
from core.domain.fusion import classify_signal, fuse_confidence
from core.enums import SignalType

CFG = ConfidenceConfig()


def test_zone_noise_below_015():
    assert classify_signal(0.0, CFG) is SignalType.NOISE
    assert classify_signal(0.149, CFG) is SignalType.NOISE


def test_zone_boundary_015_is_ambiguous():
    assert classify_signal(0.15, CFG) is SignalType.AMBIGUOUS_SPEECH


def test_zone_ambiguous_mid():
    assert classify_signal(0.30, CFG) is SignalType.AMBIGUOUS_SPEECH


def test_zone_boundary_050_is_ambiguous():
    assert classify_signal(0.50, CFG) is SignalType.AMBIGUOUS_SPEECH


def test_zone_valid_above_050():
    assert classify_signal(0.51, CFG) is SignalType.VALID_SPEECH
    assert classify_signal(1.0, CFG) is SignalType.VALID_SPEECH


def test_short_utterance_weights_acoustic_higher():
    # acoustic-only beats STT-only when short (RGS §12)
    assert fuse_confidence(0.0, 1.0, True, CFG) > fuse_confidence(1.0, 0.0, True, CFG)


def test_long_utterance_weights_stt_higher():
    assert fuse_confidence(1.0, 0.0, False, CFG) > fuse_confidence(0.0, 1.0, False, CFG)


def test_stt_only_uses_full_stt_weight():
    # acoustic absent (cold start) → STT must not be capped by the dead acoustic weight
    assert fuse_confidence(0.7, 0.0, True, CFG, acoustic_available=False) == 0.7
    assert fuse_confidence(0.7, 0.9, False, CFG, acoustic_available=False) == 0.7


def test_short_clear_stt_only_reaches_valid():
    # the bug: short "a" with good STT but no matcher must classify VALID, not AMBIGUOUS
    conf = fuse_confidence(0.7, 0.0, True, CFG, acoustic_available=False)
    assert classify_signal(conf, CFG) is SignalType.VALID_SPEECH
