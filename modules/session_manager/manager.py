"""SessionManager — the brainstem (LLD §8.1, HLD §6.1).

Side-effect thin (Rule I7): it routes signals and owns state transitions; all computation
(decisions, language parsing, learning, DB) lives in injected collaborators. Health is
orthogonal to session state (Rule 60). Every transition is validated (LLD §12).

Depends only on contracts (Rule I1/DIP). uuid/std-lib only — no vendor imports.
"""
from __future__ import annotations

import uuid
from typing import Any

from core.contracts import (
    IAudioInput,
    IChildBrain,
    IClock,
    ICorrectionParser,
    IEventSink,
    InterruptHandle,
    IPerceptionSource,
    IResponseEngine,
    ISpeaker,
)
from core.domain.transitions import assert_transition
from core.dto import DecisionDTO, EventDTO, PerceptionDTO, ResponseDTO
from core.enums import (
    CorrectionStatus,
    DecisionType,
    EventType,
    FailureReason,
    HealthState,
    PlaybackOutcome,
    ResponseType,
    SessionState,
    SignalType,
    priority_of,
)


class SessionManager:
    def __init__(
        self,
        *,
        perception: IPerceptionSource,
        brain: IChildBrain,
        response: IResponseEngine,
        parser: ICorrectionParser,
        speaker: ISpeaker,
        audio_in: IAudioInput,
        events: IEventSink,
        clock: IClock,
        interrupt: InterruptHandle,
        critical_pending: InterruptHandle,
    ) -> None:
        self._perception = perception
        self._brain = brain
        self._response = response
        self._parser = parser
        self._speaker = speaker
        self._audio_in = audio_in
        self._events = events
        self._clock = clock
        self._interrupt = interrupt
        self._critical_pending = critical_pending

        self._session_state = SessionState.BOOTING
        self._health = HealthState.HEALTHY
        self._failure_reason = FailureReason.NONE
        self._context: dict[str, Any] = {}
        self._active_response: ResponseDTO | None = None      # Rule I9 — owned active speech

    # ── observable state ─────────────────────────────────────────────────────
    @property
    def session_state(self) -> SessionState:
        return self._session_state

    @property
    def health(self) -> HealthState:
        return self._health

    @property
    def failure_reason(self) -> FailureReason:
        return self._failure_reason

    @property
    def active_response(self) -> ResponseDTO | None:
        return self._active_response

    # ── lifecycle ────────────────────────────────────────────────────────────
    def start(self) -> None:
        self._transition(SessionState.LISTENING)

    def run(self, stop: Any, poll_ms: int = 100) -> None:
        """T1 loop: process interactions until `stop` (a threading.Event) is set."""
        while not stop.is_set():
            self.step(timeout_ms=poll_ms)

    # ── transitions / health (Rule 60 keeps these orthogonal) ────────────────
    def _transition(self, to: SessionState) -> None:
        assert_transition(self._session_state, to)      # raises on illegal (LLD §12)
        self._session_state = to

    def set_health(self, state: HealthState, reason: FailureReason = FailureReason.NONE) -> None:
        self._health = state
        self._failure_reason = reason

    # ── device events (from Audio Supervisor / T3) ───────────────────────────
    def on_device_failure(self, reason: FailureReason = FailureReason.UNKNOWN) -> None:
        self._transition(SessionState.RECONNECTING)
        self.set_health(HealthState.DEGRADED, reason)

    def on_device_recovered(self) -> None:
        self._transition(SessionState.LISTENING)
        self.set_health(HealthState.HEALTHY, FailureReason.NONE)

    def on_recovery_failed(self) -> None:
        self.set_health(HealthState.FAILED, FailureReason.DEVICE_RECOVERY_FAILED)

    # ── hot-path step (one interaction) ──────────────────────────────────────
    def step(self, timeout_ms: int | None = None) -> None:
        if self._session_state in (SessionState.BOOTING, SessionState.RECONNECTING):
            return
        if self._consume_interrupt():
            return
        perception = self._perception.poll(timeout_ms)
        if perception is None:
            return
        self._route(perception)

    def _route(self, p: PerceptionDTO) -> None:
        if p.signal_type is SignalType.NOISE:               # Zone 1 — ignore (RGS §13)
            return
        if p.signal_type is SignalType.AMBIGUOUS_SPEECH:    # Zone 2 — ask repeat
            self._ask_repeat()
            return
        # Zone 3 — VALID_SPEECH. Routing precedence in AWAITING_CORRECTION (Rule I10):
        #   (1) explicit correction marker → correction
        #   (2) new-lesson intent          → normal lesson
        #   (3) bare token                 → correction (bare-token correction)
        if self._session_state is SessionState.AWAITING_CORRECTION:
            if p.is_correction_cue:
                self._handle_correction(p)
            elif p.is_new_lesson_intent:
                self._handle_normal(p)
            else:
                self._handle_correction(p)
        else:
            self._handle_normal(p)

    # ── routing handlers ─────────────────────────────────────────────────────
    def _ask_repeat(self) -> None:
        self._transition(SessionState.THINKING)
        resp = self._response.generate(
            DecisionDTO(DecisionType.ASK_REPEAT, None, "curious", "ambiguous_input", {})
        )
        if self._speak(resp).outcome is PlaybackOutcome.INTERRUPTED:
            return
        self._transition(SessionState.LISTENING)

    def _handle_normal(self, p: PerceptionDTO) -> None:
        self._transition(SessionState.THINKING)
        decision = self._brain.decide(p, self._context_snapshot())
        resp = self._response.generate(decision)
        self._context["predicted_token"] = resp.expected_token   # for correction routing (Rule I10/61)
        if self._speak(resp).outcome is PlaybackOutcome.INTERRUPTED:
            return
        # Rule 64 — EVALUATABLE expects correction
        if resp.response_type is ResponseType.EVALUATABLE:
            self._transition(SessionState.AWAITING_CORRECTION)
        else:
            self._transition(SessionState.LISTENING)

    def _handle_correction(self, p: PerceptionDTO) -> None:
        correction = self._parser.parse(p, self._context_snapshot())   # Rule 61 — parser, not learning
        if correction.status is CorrectionStatus.VALID:
            self._emit(EventType.CORRECTION_VALIDATED, {
                "correct_token": correction.correct_token,
                "predicted_token": correction.predicted_token,
                "confidence": correction.confidence,
                "severity": correction.severity.value,
            })
            self._transition(SessionState.THINKING)
            resp = self._response.generate(
                DecisionDTO(DecisionType.ACK_CORRECTION, correction.correct_token, "warm", "ack", {})
            )
            if self._speak(resp).outcome is PlaybackOutcome.INTERRUPTED:
                return
            self._transition(SessionState.LISTENING)
        else:
            # incomplete / contradictory → ask again, stay awaiting correction
            self._transition(SessionState.THINKING)
            resp = self._response.generate(
                DecisionDTO(DecisionType.ASK_REPEAT, None, "patient", "unclear_correction", {})
            )
            if self._speak(resp).outcome is PlaybackOutcome.INTERRUPTED:
                return
            self._transition(SessionState.AWAITING_CORRECTION)

    # ── speaking (Duplex Isolation, Rule 35) ─────────────────────────────────
    def _speak(self, response: ResponseDTO):
        self._transition(SessionState.SPEAKING)
        self._active_response = response                  # Rule I9
        self._audio_in.suspend()
        try:
            # Rule I8 — exception-safe: resume runs even if synth/playback throws
            result = self._speaker.speak(response, self._interrupt, self._critical_pending)
        finally:
            self._audio_in.clear_buffers()
            self._audio_in.resume()
            self._active_response = None                  # Rule I9 — cleared on all exits
        if result.outcome is PlaybackOutcome.INTERRUPTED:
            self._interrupt.clear()                       # boundary clear (Rule 38)
            self._transition(SessionState.LISTENING)
        return result

    # ── interrupt ────────────────────────────────────────────────────────────
    def _consume_interrupt(self) -> bool:
        if self._interrupt.is_set():
            self._interrupt.clear()
            if self._session_state is not SessionState.LISTENING:
                self._transition(SessionState.LISTENING)
            return True
        return False

    # ── helpers ──────────────────────────────────────────────────────────────
    def _emit(self, event_type: EventType, payload: dict) -> None:
        self._events.emit(EventDTO(
            event_id=uuid.uuid4().hex,
            event_type=event_type,
            priority=priority_of(event_type),
            payload=payload,
            created_at_ms=self._clock.now_ms(),
        ))

    def _context_snapshot(self) -> dict:
        snap = dict(self._context)                        # copy, never a live ref (HLD §8)
        snap["session_state"] = self._session_state.value
        return snap
