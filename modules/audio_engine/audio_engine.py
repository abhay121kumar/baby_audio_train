"""AudioEngine integration (LLD §8.2 + §8.3 wiring).

- MicPerceptionSource (IPerceptionSource): mic frames → light-VAD utterance segmentation →
  PerceptionEngine → PerceptionDTO. Runs perception on the caller's thread (T1; LLD §3 decision).
- ConcreteSpeaker (ISpeaker): ITTS synth → IAudioOutput chunked playback (interrupt-aware).

Pure deps: contracts + dto + config + uuid. Concrete engines arrive via the injected adapters.
"""
from __future__ import annotations

import uuid
from collections import deque
from typing import Any

from config import AudioConfig
from core.contracts import IQueue
from core.dto import AudioFrameDTO, ResponseDTO, UtteranceDTO


class ConcreteSpeaker:
    """ISpeaker — synthesize then play, returning when done or interrupted (≤200 ms blocks)."""

    def __init__(self, tts: Any, audio_out: Any) -> None:
        self._tts = tts
        self._audio_out = audio_out

    def speak(self, response: ResponseDTO, interrupt: Any, critical_pending: Any):
        pcm = self._tts.synthesize(response.text, response.tts_meta)
        sample_rate = getattr(self._tts, "sample_rate", 22050)   # real rate, read AFTER synth
        return self._audio_out.play(pcm, sample_rate, interrupt, critical_pending)


class MicPerceptionSource:
    """IPerceptionSource — assembles utterances from mic frames via energy VAD, then perceives."""

    def __init__(self, *, audio_in: Any, perception: Any, clock: Any, frame_queue: IQueue,
                 cfg: AudioConfig | None = None, frame_observer: Any = None,
                 on_capture_stats: Any = None,
                 end_silence_ms: int = 350, min_speech_ms: int = 120,
                 preroll_ms: int = 150, frame_ms: int = 20) -> None:
        self._audio_in = audio_in
        self._perception = perception
        self._clock = clock
        self._cfg = cfg or AudioConfig()
        self._frames = frame_queue          # injected Audio Queue (drop-oldest) — Rule I3 keeps modules pure
        self._frame_observer = frame_observer   # optional live meter tap (app layer)
        self._on_capture_stats = on_capture_stats   # optional (duration_s, peak_energy) callback
        self._end_silence_ms = end_silence_ms
        self._min_speech_ms = min_speech_ms
        self._preroll = deque(maxlen=max(1, preroll_ms // max(1, frame_ms)))   # pre-onset context
        self._in_speech = False
        self._buf: list[AudioFrameDTO] = []
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._peak_energy = 0.0

    def start(self) -> None:
        self._audio_in.start(self._on_frame)

    def stop(self) -> None:
        self._audio_in.stop()

    def _on_frame(self, frame: AudioFrameDTO) -> None:   # PortAudio callback thread (T2)
        self._frames.try_put(frame)
        if self._frame_observer is not None:
            self._frame_observer(frame)

    def poll(self, timeout_ms: int | None = None):
        deadline = self._clock.monotonic_ms() + (timeout_ms or 0)
        while True:
            frame = self._frames.get(timeout_ms=20)
            if frame is not None:
                utterance = self._segment(frame)
                if utterance is not None:
                    return self._perception.process(utterance)   # templates=None → STT path (acoustic later)
            if timeout_ms is not None and self._clock.monotonic_ms() >= deadline:
                return None

    def _segment(self, frame: AudioFrameDTO) -> UtteranceDTO | None:
        frame_ms = (len(frame.pcm) / 2) / frame.sample_rate * 1000.0
        if not self._in_speech:
            self._preroll.append(frame)               # keep recent frames for soft onset
            if frame.vad_is_speech:
                self._in_speech = True
                self._buf = list(self._preroll)        # include pre-roll context
                self._preroll.clear()
                self._speech_ms = frame_ms
                self._silence_ms = 0.0
                self._peak_energy = frame.energy
            return None
        # in an utterance: keep ALL frames (speech + trailing silence = post-roll context)
        self._buf.append(frame)
        if frame.vad_is_speech:
            self._speech_ms += frame_ms
            self._silence_ms = 0.0
            self._peak_energy = max(self._peak_energy, frame.energy)
        else:
            self._silence_ms += frame_ms
            if self._silence_ms >= self._end_silence_ms:
                self._in_speech = False
                if self._speech_ms >= self._min_speech_ms:
                    return self._finalize()
                self._buf, self._speech_ms, self._silence_ms, self._peak_energy = [], 0.0, 0.0, 0.0
        return None

    def _finalize(self) -> UtteranceDTO:
        pcm = b"".join(f.pcm for f in self._buf)
        sr = self._buf[0].sample_rate
        clip_ms = int(len(pcm) / 2 / sr * 1000)        # FULL clip incl pre-roll + trailing
        speech_ms = int(self._speech_ms)               # only frames above threshold
        start_ms = self._buf[0].captured_at_ms
        end_ms = self._buf[-1].captured_at_ms
        if self._on_capture_stats is not None:
            self._on_capture_stats(clip_ms / 1000.0, speech_ms / 1000.0, self._peak_energy)
        self._buf, self._speech_ms, self._silence_ms, self._peak_energy = [], 0.0, 0.0, 0.0
        return UtteranceDTO(uuid.uuid4().hex, pcm, sr, start_ms, end_ms, clip_ms)
