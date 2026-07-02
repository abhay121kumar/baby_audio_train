"""Cross-thread safety of the acoustic PRODUCER inside the live graph (Rule 6 + Rule 8).

The old crash: recognition reaches ChildBrain.decide -> token_reader.get on T1 with a connection
created on another thread. This test runs the REAL PerceptionEngine acoustic producer inside the
poll loop on T1 (driving recognize()), through the REAL threads (T1 session, T4 learning, T5 writer),
and asserts NO thread exception — i.e. the per-thread-connection fix holds for the producer path.
"""
import threading
import time

from app.container import build_baby_system
from core.dto import PlaybackResult, STTResultDTO, UtteranceDTO
from core.enums import PlaybackOutcome, SignalType
from infrastructure.clock import SystemClock
from modules.perception import PerceptionEngine
from storage.connection import SqliteDatabase


class FakeSTT:
    def transcribe(self, utterance):
        return STTResultDTO("", 0.0, 0, 0)          # empty STT -> acoustic producer drives the decision


class FakeProducerMatcher:
    def __init__(self, dist_by_blob):
        self._d = dist_by_blob

    def extract_features(self, utterance):
        return b"Q"

    def distance(self, query, b):
        return self._d[b]


class EnginePerception:
    """IPerceptionSource that runs the REAL PerceptionEngine on the caller's thread (T1)."""

    def __init__(self, engine, utterances):
        self._engine = engine
        self._items = list(utterances)
        self._lock = threading.Lock()

    def start(self): ...
    def stop(self): ...

    def poll(self, timeout_ms=None):
        with self._lock:
            if self._items:
                return self._engine.process(self._items.pop(0))   # producer runs HERE, on T1
        time.sleep(0.02)
        return None


class FakeSpeaker:
    def speak(self, response, interrupt, critical_pending):
        return PlaybackResult(PlaybackOutcome.COMPLETED, 0)


class FakeAudio:
    def start(self, on_frame): ...
    def stop(self): ...
    def suspend(self): ...
    def resume(self): ...
    def clear_buffers(self): ...


class FakeDevice:
    def try_reconnect(self):
        return True


def _utt():
    return UtteranceDTO("u1", b"\x00\x00", 16000, 0, 500, 500)


def test_acoustic_producer_through_real_threads_no_crossthread_crash(tmp_path):
    db = SqliteDatabase(str(tmp_path / "acoustic.db"))
    enrolled = {"a": [b"A"], "m": [b"M"]}
    matcher = FakeProducerMatcher({b"A": 12.0, b"M": 22.0})   # 'a' nearest, 12 <= reject -> accepted
    engine = PerceptionEngine(stt=FakeSTT(), clock=SystemClock(), matcher=matcher,
                              enrolled=enrolled, alphabet_mode=True)

    # sanity on the MAIN thread: the shared producer yields a VALID 'a'
    dto = engine.process(_utt())
    assert dto.signal_type is SignalType.VALID_SPEECH and dto.token_guess == "a"
    assert dto.match_ranking[0] == ("a", 12.0)

    perception = EnginePerception(engine, [_utt()])
    system = build_baby_system(db=db, clock=SystemClock(), perception=perception,
                               speaker=FakeSpeaker(), audio_in=FakeAudio(), device=FakeDevice())

    errors = []
    old_hook = threading.excepthook
    threading.excepthook = lambda a: errors.append(f"{a.exc_type.__name__}: {a.exc_value}")

    stop = threading.Event()
    threads = [
        threading.Thread(target=system.db_writer.run, daemon=True),          # T5
        threading.Thread(target=system.learning_engine.run, daemon=True),    # T4
        threading.Thread(target=lambda: system.session_manager.run(stop), daemon=True),  # T1
    ]
    try:
        system.session_manager.start()
        for t in threads:
            t.start()
        time.sleep(1.5)                                  # let the producer DTO flow T1 -> brain -> DB
    finally:
        stop.set()
        system.db_writer.stop()
        system.learning_engine.stop()
        for t in threads:
            t.join(timeout=3.0)
        threading.excepthook = old_hook

    assert not errors, f"thread exceptions (cross-thread crash would appear here): {errors}"
    db.close()
