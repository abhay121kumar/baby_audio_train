"""Front-end segmentation (_analyze) — Step 2B (relative threshold) + 2C (relaxed gap + anti-chop).

Regression locks for the calibration bug proven in benchmark runs #5/#6: faint slow vowels were
chopped to fragments by a fixed absolute threshold, and a loud slow vowel (I:slow, peak 0.73) was
trimmed to 0.19s by the 150ms gap-break. These tests drive _analyze with synthetic numpy signals
(no mic, no audio stored) and assert the NEW behaviour. Run with the E: venv python (has numpy).
"""
import pathlib
import sys

import numpy as np

SCRIPTS = pathlib.Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from enroll_letters import (  # noqa: E402
    ABS_FLOOR,
    MIN_RETAINED_S,
    REL_K,
    SR,
    THRESHOLD,
    _analyze,
)


def _tone(dur_s, amp, freq=300):
    t = np.arange(int(dur_s * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype("float32")


def _pad(sig, lead_s=0.1, tail_s=0.4):
    return np.concatenate([np.zeros(int(lead_s * SR), "float32"), sig,
                           np.zeros(int(tail_s * SR), "float32")]).astype("float32")


# ── 2B: a FAINT vowel keeps its body (was chopped to a fragment under the fixed 0.012 threshold) ──────
def test_faint_vowel_is_not_chopped_to_a_fragment():
    # peak 0.03 gained (like A:low 0.032) — most of the body sat below the old 0.012 absolute threshold
    sig = _pad(_tone(0.60, 0.03))
    seg, peak, dur, reasons = _analyze(sig)
    assert seg is not None and not reasons
    assert dur >= 0.50            # full ~0.6s body retained, NOT a ~0.2s loud-core fragment
    assert peak > THRESHOLD       # 0.03 > 0.012 -> passes the post-trim peak reject


# ── 2B: scale invariance — same waveform shape, faint vs loud -> same retained DURATION ───────────────
def test_relative_threshold_is_scale_invariant():
    quiet = _analyze(_pad(_tone(0.60, 0.04)))[2]
    loud = _analyze(_pad(_tone(0.60, 0.60)))[2]
    assert abs(quiet - loud) < 0.05      # duration no longer depends on absolute loudness


# ── 2C: a LOUD slow vowel with a 0.25s internal dip is kept as ONE span (the I:slow 0.19s bug) ────────
def test_slow_vowel_with_internal_dip_is_not_split():
    loud = _tone(0.20, 0.73)
    dip = (_tone(0.25, 0.73) * 0.03).astype("float32")   # 0.25s quiet stretch (> old 0.15s gap)
    tail = _tone(0.30, 0.73)
    sig = _pad(np.concatenate([loud, dip, tail]))
    seg, peak, dur, reasons = _analyze(sig)
    assert seg is not None and not reasons
    assert dur >= 0.55            # whole ~0.75s vowel retained; old 0.15s gap-break would cut at ~0.2s


# ── 2C: anti-chop floor — a short loud burst then a separate later run -> widened, never a fragment ───
def test_short_first_run_widens_to_full_voiced_span():
    burst = _tone(0.10, 0.5)
    silence = np.zeros(int(0.5 * SR), "float32")          # > GAP_S -> first run ends after the burst
    later = _tone(0.40, 0.5)
    sig = _pad(np.concatenate([burst, silence, later]), tail_s=0.2)
    seg, peak, dur, reasons = _analyze(sig)
    assert seg is not None and not reasons
    assert dur >= MIN_RETAINED_S  # widened to span burst..later, not shipped as a 0.10s fragment


# ── silence floor still rejects a dead clip (ABS_FLOOR governs; we don't recognize noise) ─────────────
def test_silence_is_rejected():
    seg, peak, dur, reasons = _analyze(_pad(_tone(0.5, 0.002), tail_s=0.1))   # peak below ABS_FLOOR
    assert seg is None and reasons
    assert peak < ABS_FLOOR or "silence" in reasons[0]
