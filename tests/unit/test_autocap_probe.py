"""Step-0 autonomous-capture probe: pure logic (verdict gate, summary, and the VAD-segmentation
reuse of the REAL MicPerceptionSource on synthetic audio -- no mic, no frozen files touched)."""
import pathlib
import sys

import numpy as np

SCRIPTS = pathlib.Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from autocap_probe import autonomous_segment, summarize, verdict  # noqa: E402
from core.dto import UtteranceDTO  # noqa: E402


def test_verdict_gate_thresholds():
    assert verdict(1.00).startswith("GREEN")
    assert verdict(0.90).startswith("GREEN")      # >=90 -> green
    assert verdict(0.89).startswith("YELLOW")
    assert verdict(0.80).startswith("YELLOW")      # 80-90 -> yellow
    assert verdict(0.79).startswith("RED")
    assert verdict(0.0).startswith("RED")


def test_summarize_counts_and_segmentation_regressions():
    trials = [
        {"letter": "a", "guided_heard": "A", "auto_heard": "A", "guided_ok": True, "auto_ok": True},
        {"letter": "e", "guided_heard": "E", "auto_heard": "A", "guided_ok": True, "auto_ok": False},  # seg effect
        {"letter": "u", "guided_heard": "O", "auto_heard": "O", "guided_ok": False, "auto_ok": False},
    ]
    s = summarize(trials)
    assert s["n"] == 3 and s["guided_correct"] == 2 and s["auto_correct"] == 1
    assert s["guided_acc"] == round(2 / 3, 10) or abs(s["guided_acc"] - 2 / 3) < 1e-9
    assert abs(s["auto_acc"] - 1 / 3) < 1e-9
    assert len(s["seg_regressions"]) == 1 and s["seg_regressions"][0]["letter"] == "e"  # guided ok, VAD wrong


def test_autonomous_segment_emits_utterance_on_speech():
    # 0.2s silence + 0.3s "speech" (RMS 0.3 >> VAD 0.012) -> the REAL MicPerceptionSource._segment
    # (via our SoundDeviceInput-faithful framing) must emit an utterance covering the speech.
    sr = 16000
    silence = np.zeros(int(0.2 * sr), dtype="float32")
    t = np.arange(int(0.3 * sr)) / sr
    speech = (0.3 * np.sin(2 * np.pi * 220 * t)).astype("float32")
    audio = np.concatenate([silence, speech])
    utt = autonomous_segment(audio)
    assert isinstance(utt, UtteranceDTO)
    assert utt.duration_ms >= 250          # speech (300ms) captured (+ preroll, some trailing)


def test_autonomous_segment_returns_none_on_pure_silence():
    audio = np.zeros(int(0.8 * 16000), dtype="float32")   # never crosses the VAD energy gate
    assert autonomous_segment(audio) is None
