"""Regression: _record's level meter must end on the PEAK, not the trailing-silence frame.

Bug (user-reported): \r overwrites the meter every chunk; the last frames of the fixed RECORD_SECONDS
window are silence, so the final visible line was 'level [          ] 0.0001' with an empty bar —
looking like nothing was captured even when loud speech came mid-clip. Fix: after the stream, print a
'(peak)' summary line reflecting the loudest frame. The mic is FAKED here (Rule 6: cover the exact
changed path without hardware). This test FAILS on the old code (no '(peak)' line).
"""
import pathlib
import sys
import types

import numpy as np

SCRIPTS = pathlib.Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _fake_sounddevice(loud_frames, silent_frames, frame):
    class FakeStream:
        def __init__(self, **kw):
            self._cb = kw["callback"]

        def __enter__(self):
            for _ in range(loud_frames):
                self._cb(frame * 0.30, frame.shape[0], None, None)        # speech
            for _ in range(silent_frames):
                self._cb(frame * 0.00002, frame.shape[0], None, None)     # trailing silence (bug trigger)
            return self

        def __exit__(self, *a):
            return False

    return types.SimpleNamespace(InputStream=FakeStream, sleep=lambda ms: None)


def test_final_meter_line_shows_peak_not_trailing_silence(monkeypatch, capsys):
    import enroll_letters as E

    frame = np.ones((160, 1), dtype=np.float32)
    monkeypatch.setitem(sys.modules, "sounddevice", _fake_sounddevice(6, 6, frame))

    audio, raw_peak = E._record(0.1)

    final = capsys.readouterr().out.split("\r")[-1]   # what is left on the meter line at the end
    assert "(peak)" in final                          # a peak-summary line was printed after the stream
    assert "#" in final                               # ...and its bar is NON-empty
    assert "0.0001" not in final                      # NOT stuck on the silent frame value
    assert raw_peak >= 0.29                            # the loud frames were genuinely captured (pre-gain)
    assert audio.size > 0


def test_record_return_contract_unchanged(monkeypatch):
    # callers (recognize_letters.py, run_baby.py, enroll) depend on (audio, raw_peak); fix is display-only
    import enroll_letters as E

    frame = np.ones((160, 1), dtype=np.float32)
    monkeypatch.setitem(sys.modules, "sounddevice", _fake_sounddevice(4, 4, frame))

    result = E._record(0.1)
    assert isinstance(result, tuple) and len(result) == 2
    audio, raw_peak = result
    assert isinstance(raw_peak, float)
    assert hasattr(audio, "size") and audio.size > 0
