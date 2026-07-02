"""SessionManager orchestration + state machine (LLD §8.1, Rules 35/60/64/L9, I7).

Driven entirely by fakes — no STT/TTS/audio engines (4B scope)."""
from types import SimpleNamespace

import pytest

from core.dto import (
    CorrectionDTO,
    DecisionDTO,
    InterruptSignalDTO,
    PerceptionDTO,
    PlaybackResult,
    ResponseDTO,
)
from core.enums import (
    CorrectionStatus,
    DecisionType,
    ErrorSeverity,
    EventPriority,
    EventType,
    FailureReason,
    HealthState,
    IntentType,
    PlaybackOutcome,
    ResponseType,
    SessionState,
    SignalType,
)
from infrastructure.clock import FakeClock
from infrastructure.queues import InterruptChannel
from modules.session_manager import SessionManager


# ── fakes ─────────────────────────────────────────────────────────────────────
class FakePerception:
    def __init__(self, items):
        self.items = list(items)

    def poll(self, timeout_ms=None):
        return self.items.pop(0) if self.items else None


class FakeBrain:
    def __init__(self):
        self.calls = 0

    def decide(self, perception, context):
        self.calls += 1
        return DecisionDTO(DecisionType.REPEAT_TOKEN, perception.token_guess, "happy", "repeat", {})


class FakeResponse:
    def generate(self, decision):
        rt = (ResponseType.EVALUATABLE if decision.decision_type is DecisionType.REPEAT_TOKEN
              else ResponseType.NON_EVALUATABLE)
        return ResponseDTO("text", rt, decision.target_token, decision.emotion, {})


class FakeParser:
    def __init__(self, status=CorrectionStatus.VALID, token="A"):
        self.status, self.token = status, token
        self.calls = 0

    def parse(self, perception, context):
        self.calls += 1
        return CorrectionDTO(IntentType.CORRECTION, self.status, self.token, "E", 0.95,
                             ErrorSeverity.MODERATE, "voice", perception.utterance_id, 0)


class FakeSpeaker:
    def __init__(self, outcome=PlaybackOutcome.COMPLETED):
        self.outcome, self.calls = outcome, 0

    def speak(self, response, interrupt, critical_pending):
        self.calls += 1
        return PlaybackResult(self.outcome, 100)


class RaisingSpeaker:
    def speak(self, response, interrupt, critical_pending):
        raise RuntimeError("synth/playback exploded")


class FakeAudioInput:
    def __init__(self):
        self.suspend_n = self.resume_n = self.clear_n = 0

    def start(self, on_frame): ...
    def stop(self): ...
    def suspend(self): self.suspend_n += 1
    def resume(self): self.resume_n += 1
    def clear_buffers(self): self.clear_n += 1


class FakeSink:
    def __init__(self):
        self.events = []

    def emit(self, event):
        self.events.append(event)


def _perc(signal, cue=False, new_lesson=False, token="A", uid="u1") -> PerceptionDTO:
    return PerceptionDTO(uid, token, 0.8, None, 0.8, signal, token, cue, 0, new_lesson)


def _build(perceptions, speaker=None, parser=None):
    fakes = SimpleNamespace(
        perception=FakePerception(perceptions),
        brain=FakeBrain(),
        response=FakeResponse(),
        parser=parser or FakeParser(),
        speaker=speaker or FakeSpeaker(),
        audio=FakeAudioInput(),
        sink=FakeSink(),
        interrupt=InterruptChannel(),
        critical=InterruptChannel(),
    )
    sm = SessionManager(
        perception=fakes.perception, brain=fakes.brain, response=fakes.response,
        parser=fakes.parser, speaker=fakes.speaker, audio_in=fakes.audio,
        events=fakes.sink, clock=FakeClock(0),
        interrupt=fakes.interrupt, critical_pending=fakes.critical,
    )
    return sm, fakes


# ── tests ─────────────────────────────────────────────────────────────────────
def test_start_boots_to_listening():
    sm, _ = _build([])
    assert sm.session_state is SessionState.BOOTING
    sm.start()
    assert sm.session_state is SessionState.LISTENING


def test_noise_is_ignored():
    sm, f = _build([_perc(SignalType.NOISE)])
    sm.start()
    sm.step()
    assert sm.session_state is SessionState.LISTENING
    assert f.speaker.calls == 0


def test_ambiguous_asks_repeat_and_returns_to_listening():
    sm, f = _build([_perc(SignalType.AMBIGUOUS_SPEECH)])
    sm.start()
    sm.step()
    assert f.speaker.calls == 1
    assert sm.session_state is SessionState.LISTENING


def test_valid_evaluatable_goes_to_awaiting_correction_with_duplex_isolation():
    sm, f = _build([_perc(SignalType.VALID_SPEECH)])
    sm.start()
    sm.step()
    assert sm.session_state is SessionState.AWAITING_CORRECTION    # Rule 64
    # Duplex Isolation (Rule 35): suspended then resumed, buffers cleared
    assert (f.audio.suspend_n, f.audio.clear_n, f.audio.resume_n) == (1, 1, 1)


def test_valid_correction_emits_critical_event_then_listening():
    sm, f = _build([_perc(SignalType.VALID_SPEECH), _perc(SignalType.VALID_SPEECH, cue=True)])
    sm.start()
    sm.step()                                   # → AWAITING_CORRECTION
    sm.step()                                   # correction handled
    assert sm.session_state is SessionState.LISTENING
    assert len(f.sink.events) == 1
    evt = f.sink.events[0]
    assert evt.event_type is EventType.CORRECTION_VALIDATED
    assert evt.priority is EventPriority.CRITICAL
    assert evt.payload["correct_token"] == "A"


def test_invalid_correction_stays_awaiting():
    sm, f = _build(
        [_perc(SignalType.VALID_SPEECH), _perc(SignalType.VALID_SPEECH, cue=True)],
        parser=FakeParser(status=CorrectionStatus.CONTRADICTORY),
    )
    sm.start()
    sm.step()                                   # → AWAITING_CORRECTION
    sm.step()                                   # contradictory correction
    assert sm.session_state is SessionState.AWAITING_CORRECTION
    assert f.sink.events == []                  # no learning event on invalid correction


def test_interrupt_during_speak_returns_to_listening():
    sm, f = _build([_perc(SignalType.VALID_SPEECH)], speaker=FakeSpeaker(PlaybackOutcome.INTERRUPTED))
    sm.start()
    sm.step()
    # interrupted mid-speech → LISTENING, NOT AWAITING_CORRECTION
    assert sm.session_state is SessionState.LISTENING


def test_interrupt_flag_preempts_step():
    sm, f = _build([_perc(SignalType.VALID_SPEECH), _perc(SignalType.VALID_SPEECH)])
    sm.start()
    sm.step()                                   # → AWAITING_CORRECTION
    f.interrupt.set(InterruptSignalDTO(source="ESC", requested_at_ms=0))
    remaining_before = len(f.perception.items)
    sm.step()                                   # interrupt consumed first
    assert sm.session_state is SessionState.LISTENING
    assert len(f.perception.items) == remaining_before   # perception NOT polled


def test_device_failure_then_recovery():
    sm, _ = _build([])
    sm.start()
    sm.on_device_failure(FailureReason.UNKNOWN)
    assert sm.session_state is SessionState.RECONNECTING
    assert sm.health is HealthState.DEGRADED
    sm.on_device_recovered()
    assert sm.session_state is SessionState.LISTENING
    assert sm.health is HealthState.HEALTHY


def test_recovery_failed_sets_failed_health_without_session_explosion():
    sm, _ = _build([])
    sm.start()
    sm.on_device_failure()
    sm.on_recovery_failed()
    assert sm.health is HealthState.FAILED
    assert sm.failure_reason is FailureReason.DEVICE_RECOVERY_FAILED
    assert sm.session_state is SessionState.RECONNECTING   # health is orthogonal (Rule 60)


# ── Rule I8 — exception-safe duplex isolation ────────────────────────────────
def test_mic_resumes_even_if_speaker_throws():
    sm, f = _build([_perc(SignalType.VALID_SPEECH)], speaker=RaisingSpeaker())
    sm.start()
    with pytest.raises(RuntimeError):
        sm.step()
    assert f.audio.resume_n == 1           # finally ran — mic not left dead (Rule I8)
    assert sm.active_response is None       # Rule I9 — cleared even on exception


# ── Rule I9 — active speech cleared after normal speech ───────────────────────
def test_active_response_cleared_after_speech():
    sm, _ = _build([_perc(SignalType.VALID_SPEECH)])
    sm.start()
    sm.step()
    assert sm.active_response is None


# ── Rule I10 — routing precedence in AWAITING_CORRECTION ─────────────────────
def test_new_lesson_intent_takes_lesson_path_not_correction():
    sm, f = _build([_perc(SignalType.VALID_SPEECH),
                    _perc(SignalType.VALID_SPEECH, new_lesson=True)])
    sm.start()
    sm.step()                               # → AWAITING_CORRECTION
    sm.step()                               # new-lesson intent → normal lesson, NOT correction
    assert f.parser.calls == 0              # correction parser never invoked
    assert f.brain.calls == 2              # treated as a fresh lesson
    assert f.sink.events == []             # no correction event
    assert sm.session_state is SessionState.AWAITING_CORRECTION


def test_bare_token_in_awaiting_is_treated_as_correction():
    sm, f = _build([_perc(SignalType.VALID_SPEECH),
                    _perc(SignalType.VALID_SPEECH, cue=False, new_lesson=False)])
    sm.start()
    sm.step()                               # → AWAITING_CORRECTION
    sm.step()                               # bare token → correction (Rule I10 case 3)
    assert f.parser.calls == 1
    assert len(f.sink.events) == 1
    assert sm.session_state is SessionState.LISTENING
