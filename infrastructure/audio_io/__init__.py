"""Audio I/O adapters over sounddevice/PortAudio (IAudioInput / IAudioOutput).

Heavy libs (sounddevice, numpy) are imported lazily inside methods so importing this module is
safe without them installed (Rule I1 — vendor imports confined here). Phase-1 engine per Rule L5.
Validated on real hardware at launch.
"""
from __future__ import annotations

import threading
from typing import Any, Callable

from core.dto import AudioFrameDTO, PlaybackResult
from core.enums import PlaybackOutcome


class SoundDeviceInput:
    """IAudioInput — mic capture with light VAD (energy gate). Delivers AudioFrameDTO per block."""

    def __init__(self, clock: Any, sample_rate: int = 16000, frame_ms: int = 20,
                 energy_threshold: float = 0.01, input_gain: float = 1.0) -> None:
        self._clock = clock
        self._sample_rate = sample_rate
        self._frame_ms = frame_ms
        self._energy_threshold = energy_threshold
        self._input_gain = input_gain
        self._stream = None
        self._suspended = False
        self._seq = 0

    def start(self, on_frame: Callable[[AudioFrameDTO], None]) -> None:
        import numpy as np  # type: ignore
        import sounddevice as sd  # type: ignore

        block = int(self._sample_rate * self._frame_ms / 1000)

        def _cb(indata, frames, time_info, status):           # PortAudio callback thread (T2)
            if self._suspended:
                return
            samples = indata[:, 0].astype("float32") * self._input_gain    # lift low mic
            np.clip(samples, -1.0, 1.0, out=samples)
            energy = float(np.sqrt(np.mean(samples * samples))) if frames else 0.0
            pcm = (samples * 32768.0).astype("int16").tobytes()
            self._seq += 1
            on_frame(AudioFrameDTO(
                seq=self._seq, pcm=pcm, sample_rate=self._sample_rate,
                captured_at_ms=self._clock.now_ms(), energy=energy,
                vad_is_speech=energy >= self._energy_threshold,
            ))

        self._stream = sd.InputStream(
            samplerate=self._sample_rate, channels=1, dtype="float32",
            blocksize=block, callback=_cb)
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def suspend(self) -> None:        # Duplex Isolation (Rule 35)
        self._suspended = True

    def resume(self) -> None:
        self._suspended = False

    def clear_buffers(self) -> None:
        pass                          # frames are pushed straight to the queue; nothing buffered here


class SoundDeviceOutput:
    """IAudioOutput — chunked playback; aborts within one block on interrupt/critical (Rule 38/L10)."""

    def __init__(self, sample_rate: int = 22050, block_ms: int = 50) -> None:
        self._sample_rate = sample_rate
        self._block_ms = block_ms
        self._stop = threading.Event()

    def play(self, pcm: bytes, sample_rate: int, interrupt: Any, critical_pending: Any) -> PlaybackResult:
        import numpy as np  # type: ignore
        import sounddevice as sd  # type: ignore

        self._stop.clear()
        data = np.frombuffer(pcm, dtype="int16")
        if data.size == 0:
            return PlaybackResult(PlaybackOutcome.COMPLETED, 0)
        total_ms = len(data) * 1000 // sample_rate
        try:
            sd.play(data, sample_rate)                 # smooth single-buffer playback
            waited = 0
            while True:                                # poll for interrupt (~block_ms latency, Rule 38)
                if self._stop.is_set() or interrupt.is_set() or critical_pending.is_set():
                    sd.stop()
                    return PlaybackResult(PlaybackOutcome.INTERRUPTED, waited)
                stream = sd.get_stream()
                if stream is None or not stream.active:
                    break
                sd.sleep(self._block_ms)
                waited += self._block_ms
            return PlaybackResult(PlaybackOutcome.COMPLETED, total_ms)
        except Exception:
            sd.stop()
            return PlaybackResult(PlaybackOutcome.FAILED, 0)

    def stop(self) -> None:
        self._stop.set()
