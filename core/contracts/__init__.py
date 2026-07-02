"""Interface contracts (LLD v1.2 §7). Protocols only — Rule T9/T10/L6.

core/ and modules/ depend on THESE, never on concrete engines (Rule I1).
Connection types are typed as Any so core never imports sqlite3 (Rule I1).
"""
from __future__ import annotations

from typing import Any, Callable, Protocol, TypeVar, runtime_checkable

from core.dto import (
    AcousticTemplateDTO,
    AudioFrameDTO,
    CorrectionDTO,
    DecisionDTO,
    EventDTO,
    InterruptSignalDTO,
    MatchResultDTO,
    PerceptionDTO,
    PlaybackResult,
    ResponseDTO,
    STTResultDTO,
    TokenMasteryDTO,
    UtteranceDTO,
)
from core.enums import PutResult

T = TypeVar("T")


@runtime_checkable
class IClock(Protocol):                                  # Rule T10/T12
    def now_ms(self) -> int: ...
    def monotonic_ms(self) -> int: ...
    def sleep_ms(self, ms: int) -> None: ...


@runtime_checkable
class InterruptHandle(Protocol):                         # Rule 38 / L13
    def is_set(self) -> bool: ...
    def poll(self) -> InterruptSignalDTO | None: ...
    def clear(self) -> None: ...


class IAudioInput(Protocol):                             # HLD §6.2
    def start(self, on_frame: Callable[[AudioFrameDTO], None]) -> None: ...
    def stop(self) -> None: ...
    def suspend(self) -> None: ...                       # Duplex Isolation (Rule 35)
    def resume(self) -> None: ...
    def clear_buffers(self) -> None: ...


class IAudioOutput(Protocol):                            # HLD §6.2
    def play(
        self,
        pcm: bytes,
        sample_rate: int,
        interrupt: InterruptHandle,
        critical_pending: InterruptHandle,               # Rule L10 — abort on CRITICAL device event
    ) -> PlaybackResult: ...
    def stop(self) -> None: ...                          # immediate, ≤200 ms (Rule 38)


class ISTT(Protocol):                                    # Rule L6 — engine deferred
    def transcribe(self, utterance: UtteranceDTO) -> STTResultDTO: ...


class ITTS(Protocol):                                    # Rule L6
    def synthesize(self, text: str, meta: dict) -> bytes: ...   # → PCM16


class IAcousticMatcher(Protocol):                        # Rule L4
    def extract_features(self, utterance: UtteranceDTO) -> bytes: ...
    def match(self, features: bytes, templates: list[AcousticTemplateDTO]) -> MatchResultDTO: ...


class IQueue(Protocol[T]):                               # LLD §4
    def put(self, item: T, timeout_ms: int | None = None) -> bool: ...
    def get(self, timeout_ms: int | None = None) -> T | None: ...
    def try_put(self, item: T) -> PutResult: ...
    def qsize(self) -> int: ...
    def close(self) -> None: ...


class IDatabase(Protocol):                               # Rule 59 — Connection typed Any (Rule I1)
    def writer_connection(self) -> Any: ...              # exactly one; used only by DBWriter (T5)
    def readonly_connection(self) -> Any: ...            # mode=ro, per-thread


# ── Repositories (DB access only via repositories — Rule 26) ──────────────────
class ITokenMasteryRepo(Protocol):
    def get(self, token: str) -> TokenMasteryDTO | None: ...
    def upsert(self, dto: TokenMasteryDTO) -> None: ...


class IAcousticMemoryRepo(Protocol):
    def list_for_token(self, token: str) -> list[AcousticTemplateDTO]: ...
    def upsert_bounded(self, dto: AcousticTemplateDTO, max_n: int) -> None: ...   # N=5 (RGS §17)


class ICorrectionsLogRepo(Protocol):
    def append(self, dto: Any) -> None: ...              # append-only, never coalesced


class IChildStateRepo(Protocol):
    def load(self) -> dict: ...
    def checkpoint(self, state: dict) -> None: ...


class ISessionHistoryRepo(Protocol):
    def start(self, session_id: str, started_ms: int) -> None: ...
    def finalize(self, session_id: str, ended_ms: int, summary: str, stats: dict) -> None: ...


class IConfusionRepo(Protocol):
    def neighbors(self, token: str) -> list[tuple[str, float]]: ...
    def upsert(self, token_a: str, token_b: str, weight: float, ts_ms: int) -> None: ...


# ── Module-facing contracts orchestrated by SessionManager (DIP — Rule I7) ────
class IPerceptionSource(Protocol):
    """Yields finalized PerceptionDTOs (the Audio-Queue→Perception result on T1)."""
    def poll(self, timeout_ms: int | None = None) -> PerceptionDTO | None: ...


class IChildBrain(Protocol):
    def decide(self, perception: PerceptionDTO, context: dict) -> DecisionDTO: ...


class IResponseEngine(Protocol):
    def generate(self, decision: DecisionDTO) -> ResponseDTO: ...


class ICorrectionParser(Protocol):                  # Rule 61 — language parsing lives here, not in learning
    def parse(self, perception: PerceptionDTO, context: dict) -> CorrectionDTO: ...


class ISpeaker(Protocol):
    """Synthesize + play a response, returning when done or interrupted (≤200 ms)."""
    def speak(
        self, response: ResponseDTO, interrupt: InterruptHandle, critical_pending: InterruptHandle
    ) -> PlaybackResult: ...


class IEventSink(Protocol):
    """Cold-path event emission (wraps the Event Queue; SessionManager stays thin)."""
    def emit(self, event: EventDTO) -> None: ...


class ISignalSetter(Protocol):
    """Settable interrupt-style signal (e.g. critical_pending; only its owner sets — Rule L13)."""
    def set(self, signal: InterruptSignalDTO) -> None: ...
    def is_set(self) -> bool: ...


class IRecoverableDevice(Protocol):
    """A device the AudioSupervisor can attempt to bring back (concrete adapter deferred — L5)."""
    def try_reconnect(self) -> bool: ...
