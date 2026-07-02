"""TTS adapter — pyttsx3 (ITTS). Phase-1: zero model download, offline SAPI (Rule L5/L6).

synthesize() renders to PCM16 by saving to a temp WAV then reading it back, so playback stays
behind IAudioOutput (interrupt-controllable, Rule 38). Swap to Piper later for warmer voice.
"""
from __future__ import annotations

import wave
from pathlib import Path

# Rule 1: temp audio stays on E: (NEVER C:\...\Temp via tempfile.gettempdir()).
_TMP_DIR = Path(__file__).resolve().parents[2] / ".tmp"


class Pyttsx3TTS:
    def __init__(self, rate: int = 150) -> None:
        self._rate = rate
        self._engine = None
        self._sr = 22050          # updated from the actual rendered WAV (avoids garbled playback)

    def _ensure_engine(self):
        if self._engine is None:
            import pyttsx3  # type: ignore
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", self._rate)
        return self._engine

    def synthesize(self, text: str, meta: dict) -> bytes:
        engine = self._ensure_engine()
        if "speech_rate" in meta:
            engine.setProperty("rate", int(self._rate * float(meta["speech_rate"])))
        _TMP_DIR.mkdir(exist_ok=True)
        tmp = _TMP_DIR / "baby_tts.wav"
        engine.save_to_file(text, str(tmp))
        engine.runAndWait()
        with wave.open(str(tmp), "rb") as w:
            self._sr = w.getframerate()          # use the real rate, not a guess
            return w.readframes(w.getnframes())

    @property
    def sample_rate(self) -> int:
        return self._sr
