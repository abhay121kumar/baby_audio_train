"""End-to-end on the REAL threads (T1 session, T4 learning, T5 writer), audio faked.

This is the definitive cross-thread test: each thread touches the DB on its OWN connection,
and the full loop recognize->respond->correct->learn->persist must run with NO thread exception
and actually write to SQLite.
"""
import threading
import time

from app.container import build_baby_system
from core.dto import PerceptionDTO, PlaybackResult
from core.enums import PlaybackOutcome, SignalType
from infrastructure.clock import SystemClock
from storage.connection import SqliteDatabase
from storage.repositories import TokenMasteryRepo


class ScriptedPerception:
    def __init__(self, items):
        self._items = list(items)
        self._lock = threading.Lock()

    def start(self): ...
    def stop(self): ...

    def poll(self, timeout_ms=None):
        with self._lock:
            if self._items:
                return self._items.pop(0)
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


def test_full_loop_on_real_threads_persists(tmp_path):
    db = SqliteDatabase(str(tmp_path / "live.db"))
    perception = ScriptedPerception([
        PerceptionDTO("u1", "a", 0.9, None, 0.9, SignalType.VALID_SPEECH, "a", False, 0),       # lesson
        PerceptionDTO("u2", "no, e", 0.9, None, 0.9, SignalType.VALID_SPEECH, None, True, 0),    # correction
    ])
    system = build_baby_system(db=db, clock=SystemClock(), perception=perception,
                               speaker=FakeSpeaker(), audio_in=FakeAudio(), device=FakeDevice())

    errors = []
    old_hook = threading.excepthook
    threading.excepthook = lambda args: errors.append(f"{args.exc_type.__name__}: {args.exc_value}")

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
        time.sleep(2.0)                                  # let the real threads process the loop
    finally:
        stop.set()
        system.db_writer.stop()
        system.learning_engine.stop()
        for t in threads:
            t.join(timeout=3.0)
        threading.excepthook = old_hook

    assert not errors, f"thread exceptions: {errors}"    # the cross-thread crash would appear here
    # correction validated → learning → DBWriter → persisted on T5's own connection
    mastery = TokenMasteryRepo(db.connection).get("e")
    assert mastery is not None and mastery.attempts >= 1
    db.close()
