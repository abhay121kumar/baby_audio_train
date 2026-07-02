"""STT adapter — faster-whisper (ISTT). Phase-1 engine choice (Rule L5/L6).

Lazy import; CPU int8. Model files cache under the E-drive venv cache (HF_HOME set by setup).
"""
from __future__ import annotations

from core.dto import STTResultDTO, UtteranceDTO


class FasterWhisperSTT:
    def __init__(self, model_size: str = "base.en", clock=None) -> None:
        self._model_size = model_size
        self._clock = clock
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel  # type: ignore
            self._model = WhisperModel(self._model_size, device="cpu", compute_type="int8")
        return self._model

    def transcribe(self, utterance: UtteranceDTO) -> STTResultDTO:
        import numpy as np  # type: ignore

        model = self._ensure_model()
        audio = np.frombuffer(utterance.pcm, dtype="int16").astype("float32") / 32768.0
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 0:
            audio = audio / peak * 0.3        # normalize level so recognition isn't hurt by a quiet mic
        if audio.size < 16000:                # pad to >=1s: Whisper hallucinates on very short clips
            audio = np.pad(audio, (0, 16000 - audio.size))
        started = self._clock.now_ms() if self._clock else 0
        segments, _info = model.transcribe(
            audio, language="en", beam_size=5, temperature=0.0,
            condition_on_previous_text=False,                 # don't carry hallucinated context
            no_speech_threshold=0.6,
            # NOTE: no initial_prompt — Whisper echoes it back ("A B C D E M.") on short clips.
        )
        seg_list = list(segments)
        text = "".join(s.text for s in seg_list).strip()
        # confidence from avg log-prob: exp(logprob) ∈ (0,1]; empty text → 0
        if seg_list and text:
            import math
            avg = sum(getattr(s, "avg_logprob", -1.0) for s in seg_list) / len(seg_list)
            conf = max(0.0, min(1.0, math.exp(avg)))
        else:
            conf = 0.0
        latency = (self._clock.now_ms() - started) if self._clock else 0
        return STTResultDTO(text=text, confidence=conf, started_ms=started, latency_ms=latency)
