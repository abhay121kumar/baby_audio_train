"""End-to-end: the whole brain wired via app.container, only audio faked.

Proves the full loop: perception → ChildBrain → ResponseEngine → (correction) → CorrectionParser
→ event → LearningEngine → PersistenceIntent → DBWriter → SQLite. Real cognition + real storage.
"""
import pytest

from app.container import build_baby_system
from core.dto import PerceptionDTO, PlaybackResult
from core.enums import PlaybackOutcome, SessionState, SignalType
from infrastructure.clock import FakeClock
from storage.connection import SqliteDatabase
from storage.repositories import ConfusionRepo, TokenMasteryRepo


# ── fake audio edge (everything else is real) ────────────────────────────────
class FakePerceptionSource:
    def __init__(self, items):
        self.items = list(items)

    def poll(self, timeout_ms=None):
        return self.items.pop(0) if self.items else None


class FakeSpeaker:
    def __init__(self):
        self.spoken = []

    def speak(self, response, interrupt, critical_pending):
        self.spoken.append(response.text)
        return PlaybackResult(PlaybackOutcome.COMPLETED, 100)


class FakeAudioInput:
    def start(self, on_frame): ...
    def stop(self): ...
    def suspend(self): ...
    def resume(self): ...
    def clear_buffers(self): ...


class FakeDevice:
    def try_reconnect(self):
        return True


def _perc(text, token, cue, signal=SignalType.VALID_SPEECH, uid="u") -> PerceptionDTO:
    return PerceptionDTO(uid, text, 0.9, None, 0.9, signal, token, cue, 0, False)


def test_full_teaching_loop_persists_learning(tmp_path):
    db = SqliteDatabase(str(tmp_path / "baby.db"))
    speaker = FakeSpeaker()
    perception = FakePerceptionSource([
        _perc("A", "a", cue=False, uid="u1"),       # teacher says A → baby attempts → AWAITING
        _perc("no, E", None, cue=True, uid="u2"),   # correction → learn E, confuse a→e
    ])
    sys = build_baby_system(
        db=db, clock=FakeClock(1000), perception=perception, speaker=speaker,
        audio_in=FakeAudioInput(), device=FakeDevice(),
    )
    sm = sys.session_manager

    sm.start()
    assert sm.session_state is SessionState.LISTENING

    sm.step()                                        # process "A"
    assert sm.session_state is SessionState.AWAITING_CORRECTION
    assert speaker.spoken                            # baby attempted the token

    sm.step()                                        # process correction
    assert sm.session_state is SessionState.LISTENING

    # cold lane: drain event → compute → persist
    assert sys.learning_engine.process_pending() == 1
    sys.db_writer.drain_and_process()

    conn = db.writer_connection()
    mastery = TokenMasteryRepo(conn).get("e")
    assert mastery is not None and mastery.attempts == 1     # corrected token recorded
    assert ConfusionRepo(conn).neighbors("a") == [("e", 0.1)]  # directional confusion (Rule I12)

    db.close()


class FakeSTT:
    """Returns queued (text, confidence) per utterance."""
    def __init__(self, scripted):
        self._q = list(scripted)

    def transcribe(self, utterance):
        from core.dto import STTResultDTO
        text, conf = self._q.pop(0)
        return STTResultDTO(text, conf, 0, 5)


class UtterancePerceptionSource:
    """Feeds scripted utterances through the REAL PerceptionEngine (exercises fusion)."""
    def __init__(self, perception_engine, utterances):
        self._pe = perception_engine
        self._utts = list(utterances)

    def start(self): ...
    def stop(self): ...

    def poll(self, timeout_ms=None):
        if not self._utts:
            return None
        return self._pe.process(self._utts.pop(0))


def test_short_utterance_through_real_perception_persists_correction(tmp_path):
    # Full path INCLUDING fusion: short "a" → VALID lesson → "no, it's a" correction → persisted.
    from core.dto import UtteranceDTO
    from infrastructure.clock import FakeClock
    from modules.perception import PerceptionEngine

    db = SqliteDatabase(str(tmp_path / "p.db"))
    stt = FakeSTT([("a", 0.7), ("no, it's a", 0.8)])
    pe = PerceptionEngine(stt=stt, clock=FakeClock(0))
    utts = [UtteranceDTO("u1", b"\x00\x00", 16000, 0, 500, 500),     # short "a"
            UtteranceDTO("u2", b"\x00\x00", 16000, 0, 1200, 1200)]   # longer correction
    sys = build_baby_system(
        db=db, clock=FakeClock(1000), perception=UtterancePerceptionSource(pe, utts),
        speaker=FakeSpeaker(), audio_in=FakeAudioInput(), device=FakeDevice(),
    )
    sm = sys.session_manager
    sm.start()
    sm.step()                                        # "a" → must be VALID → AWAITING (the fix)
    assert sm.session_state is SessionState.AWAITING_CORRECTION
    sm.step()                                        # "no, it's a" → correction
    sys.learning_engine.process_pending()
    sys.db_writer.drain_and_process()
    assert TokenMasteryRepo(db.writer_connection()).get("a") is not None   # learning persisted
    db.close()


def test_noise_does_not_advance_state(tmp_path):
    db = SqliteDatabase(str(tmp_path / "b.db"))
    perception = FakePerceptionSource([_perc("", None, cue=False, signal=SignalType.NOISE)])
    sys = build_baby_system(
        db=db, clock=FakeClock(0), perception=perception, speaker=FakeSpeaker(),
        audio_in=FakeAudioInput(), device=FakeDevice(),
    )
    sys.session_manager.start()
    sys.session_manager.step()
    assert sys.session_manager.session_state is SessionState.LISTENING
    db.close()
