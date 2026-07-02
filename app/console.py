"""Console reporter + logging wrappers for the interactive teaching session.

All terminal I/O lives here (app layer) — core/modules stay pure. The wrappers implement
IPerceptionSource / ISpeaker by delegation, so the same graph runs silently in tests.

Warm, child-like (the baby is "Nexa"). A soft volume wave shows ONLY while you speak, plus a
per-utterance capture summary (duration + peak level) for debugging. Everything printed here is
mirrored into the single session log by the Tee installed in main (Rule: one log, all output).
ASCII-only (cp1252 consoles crash on emoji/box chars).
"""
from __future__ import annotations

from typing import Any

from core.domain.recognition import DEFAULT_CLOSE_MARGIN
from core.dto import PerceptionDTO, ResponseDTO
from core.enums import ResponseType, SignalType


class ConsoleReporter:
    def __init__(self, threshold: float, name: str = "Nexa", meter_every: int = 10) -> None:
        self._threshold = threshold
        self._name = name
        self._meter_every = meter_every
        self._n = 0
        self._was_speech = False
        self._peak = 0.0

    def banner(self) -> None:
        print(f"\n  {self._name} is awake and listening.  Say a letter, like \"A\".")
        print("  (when she answers, say  \"no, A\"  or  \"wrong, it's A\"  to correct her)")
        print("  ---------------------------------------------------------------\n")

    def meter(self, frame: Any) -> None:
        # warm: a soft volume wave shown ONLY while you speak (no machine spam during silence)
        speech = frame.vad_is_speech
        if speech and not self._was_speech:
            print(f"\n  ...{self._name} is listening to you...", flush=True)
        if not speech and self._was_speech:
            print("", flush=True)
        self._was_speech = speech
        if not speech:
            return
        self._n += 1
        if self._n % self._meter_every:
            return
        level = max(1, min(16, int(frame.energy / (self._threshold * 2) * 16)))
        print("\r   you  ((( " + "~" * level + " )))      ", end="", flush=True)

    def on_capture_stats(self, clip_s: float, speech_s: float, peak_energy: float) -> None:
        # honest debug: full clip length (incl pre/post-roll) AND speech-only seconds + loudness
        print(f"   [captured {clip_s:.2f}s clip ({speech_s:.2f}s speech), peak {peak_energy:.4f}]", flush=True)

    def on_captured(self, dto: PerceptionDTO) -> None:
        if dto.signal_type is SignalType.NOISE:
            print("   (that was too quiet / just noise -- say it a bit louder)", flush=True)
            return
        if dto.match_ranking:
            # acoustic producer ran -> same "heard / Top matches" view as the standalone live test
            ranking = dto.match_ranking
            if dto.signal_type is SignalType.VALID_SPEECH and dto.token_guess:
                margin = (ranking[1][1] - ranking[0][1]) if len(ranking) > 1 else float("inf")
                close = (f"   (close call: {ranking[0][0].upper()} vs {ranking[1][0].upper()}, "
                         f"margin {margin:.1f})") if margin < DEFAULT_CLOSE_MARGIN else ""
                print(f"   Nexa heard: {dto.token_guess.upper()}{close}", flush=True)
            else:
                best = ranking[0]
                print(f"   Nexa heard: (not sure -- closest {best[0].upper()} at {best[1]:.1f}, "
                      f"say it again)", flush=True)
            print("   Top matches:", flush=True)
            for tok, dist in ranking[:4]:
                print(f"     {tok.upper()} -> distance {dist:.1f}", flush=True)
            return
        soft = "  (I almost got it -- say it again?)" if dto.signal_type is SignalType.AMBIGUOUS_SPEECH else ""
        print(f'   You said:  "{dto.raw_text}"   [conf={dto.fusion_confidence:.2f}, '
              f'heard-as={dto.token_guess}]{soft}', flush=True)

    def on_baby(self, response: ResponseDTO) -> None:
        hint = ('   (say  "no, A"  if she got it wrong)'
                if response.response_type is ResponseType.EVALUATABLE else "")
        print(f'   {self._name}:  "{response.text}"{hint}', flush=True)


class LoggingPerceptionSource:
    def __init__(self, inner: Any, reporter: ConsoleReporter) -> None:
        self._inner = inner
        self._reporter = reporter

    def start(self) -> None:
        self._inner.start()

    def stop(self) -> None:
        self._inner.stop()

    def poll(self, timeout_ms: int | None = None):
        dto = self._inner.poll(timeout_ms)
        if dto is not None:
            self._reporter.on_captured(dto)
        return dto


class LoggingSpeaker:
    def __init__(self, inner: Any, reporter: ConsoleReporter) -> None:
        self._inner = inner
        self._reporter = reporter

    def speak(self, response: ResponseDTO, interrupt: Any, critical_pending: Any):
        self._reporter.on_baby(response)
        result = self._inner.speak(response, interrupt, critical_pending)
        print(f"   [voice: {result.outcome.value}, {result.played_ms}ms]", flush=True)
        return result
