"""Cross-thread SQLite safety (regression for the session-thread ProgrammingError).

Reproduces the live crash: a repo / ChildBrain DB read executed on a DIFFERENT thread than the
one that built the system. With per-thread connections this must NOT raise.
"""
import threading

import pytest

from app.container import build_baby_system
from core.dto import PerceptionDTO, PlaybackResult, TokenMasteryDTO
from core.enums import PlaybackOutcome, SessionState, SignalType
from infrastructure.clock import FakeClock
from storage.connection import SqliteDatabase
from storage.repositories import TokenMasteryRepo


def test_repo_read_from_other_thread(tmp_path):
    db = SqliteDatabase(str(tmp_path / "t.db"))
    repo = TokenMasteryRepo(db.connection)                  # per-thread getter
    repo.upsert(TokenMasteryDTO("a", 0.5, 1, 0, 0.3, 0))
    db.connection().commit()

    out = {}

    def worker():
        try:
            out["got"] = repo.get("a")                      # different thread — must not crash
        except Exception as e:                              # noqa: BLE001
            out["err"] = repr(e)

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert "err" not in out, out.get("err")
    assert out["got"] is not None and out["got"].mastery == 0.5
    db.close()


class _Perc:
    def __init__(self, items):
        self.items = list(items)

    def start(self): ...
    def stop(self): ...
    def poll(self, timeout_ms=None):
        return self.items.pop(0) if self.items else None


class _Speaker:
    def speak(self, response, interrupt, critical_pending):
        return PlaybackResult(PlaybackOutcome.COMPLETED, 0)


class _Audio:
    def start(self, on_frame): ...
    def stop(self): ...
    def suspend(self): ...
    def resume(self): ...
    def clear_buffers(self): ...


class _Device:
    def try_reconnect(self):
        return True


def test_session_step_db_read_on_worker_thread(tmp_path):
    # Exact crash path: SessionManager.step -> ChildBrain.decide -> token_reader.get, run on a
    # thread other than the build thread (mirrors the live session thread).
    db = SqliteDatabase(str(tmp_path / "s.db"))
    perc = _Perc([PerceptionDTO("u", "a", 0.9, None, 0.9, SignalType.VALID_SPEECH, "a", False, 0)])
    sysm = build_baby_system(db=db, clock=FakeClock(0), perception=perc, speaker=_Speaker(),
                             audio_in=_Audio(), device=_Device())
    sysm.session_manager.start()

    err = {}

    def run_step():
        try:
            sysm.session_manager.step()                     # ChildBrain reads token_mastery here
        except Exception as e:                              # noqa: BLE001
            err["e"] = repr(e)

    t = threading.Thread(target=run_step)
    t.start()
    t.join()
    assert "e" not in err, err.get("e")
    assert sysm.session_manager.session_state is SessionState.AWAITING_CORRECTION
    db.close()
