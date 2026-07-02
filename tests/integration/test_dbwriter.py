"""DBWriter end-to-end: persist, coalesce, retry, degrade (Rule 59, HLD §17)."""
import sqlite3

import pytest

from core.dto import PersistenceIntentDTO
from core.enums import PersistOp
from infrastructure.clock import FakeClock
from infrastructure.queues import BoundedQueue
from storage.connection import SqliteDatabase
from storage.dbwriter import DBWriter, IntentApplier
from storage.repositories import (
    AcousticMemoryRepo,
    ChildStateRepo,
    ConfusionRepo,
    CorrectionsLogRepo,
    SessionHistoryRepo,
    TokenMasteryRepo,
)


@pytest.fixture()
def env(tmp_path):
    db = SqliteDatabase(str(tmp_path / "b.db"))
    conn = db.writer_connection()
    repos = {
        "token_mastery": TokenMasteryRepo(conn),
        "acoustic_memory": AcousticMemoryRepo(conn),
        "corrections_log": CorrectionsLogRepo(conn),
        "child_state": ChildStateRepo(conn),
        "session_history": SessionHistoryRepo(conn),
        "confusion": ConfusionRepo(conn),
    }
    applier = IntentApplier(repos)
    queue: BoundedQueue = BoundedQueue(capacity=512)
    writer = DBWriter(queue, applier, conn, FakeClock(0))
    try:
        yield queue, writer, repos
    finally:
        db.close()


def _mastery(token: str, value: float, i: int) -> PersistenceIntentDTO:
    return PersistenceIntentDTO(
        version=1, op=PersistOp.UPDATE_TOKEN_MASTERY,
        payload={"token": token, "mastery": value, "attempts": i, "successes": i,
                 "alpha": 0.3, "last_seen_ms": i},
        intent_id=str(i), coalescible=True, created_at_ms=i,
        coalesce_key=f"UPDATE_TOKEN_MASTERY:{token}",
    )


def test_persists_and_coalesces_state_writes(env):
    queue, writer, repos = env
    queue.try_put(_mastery("A", 0.1, 1))
    queue.try_put(_mastery("A", 0.9, 2))
    assert writer.drain_and_process() == 2
    assert repos["token_mastery"].get("A").mastery == 0.9     # only last survives


def test_event_history_all_persisted(env):
    queue, writer, repos = env
    for i in range(3):
        queue.try_put(PersistenceIntentDTO(
            version=1, op=PersistOp.INSERT_CORRECTION_LOG,
            payload={"ts_ms": i, "predicted": "E", "correct_token": "A", "confidence": 0.9,
                     "severity": "MODERATE", "status": "VALID", "session_id": "s"},
            intent_id=str(i), coalescible=False, created_at_ms=i, coalesce_key=None,
        ))
    writer.drain_and_process()
    assert repos["corrections_log"].count() == 3


def test_child_state_and_confusion_branches(env):
    queue, writer, repos = env
    queue.try_put(PersistenceIntentDTO(
        1, PersistOp.UPDATE_CHILD_STATE,
        {"current_stage": "stage2", "emotional_ctx": {"mood": "happy"},
         "checkpoint": {"x": 1}, "updated_ms": 10},
        "i1", True, 10, "UPDATE_CHILD_STATE"))
    queue.try_put(PersistenceIntentDTO(
        1, PersistOp.UPSERT_CONFUSION,
        {"token_a": "A", "token_b": "E", "weight": 0.4, "ts_ms": 5},
        "i2", True, 5, "UPSERT_CONFUSION:A:E"))
    writer.drain_and_process()
    assert repos["child_state"].load()["current_stage"] == "stage2"
    assert repos["confusion"].neighbors("A") == [("E", 0.4)]


def test_retry_on_locked_then_succeeds(env, monkeypatch):
    queue, writer, repos = env
    real = writer._applier.apply
    calls = {"n": 0}

    def flaky(intent):
        if calls["n"] < 2:
            calls["n"] += 1
            raise sqlite3.OperationalError("database is locked")
        return real(intent)

    monkeypatch.setattr(writer._applier, "apply", flaky)
    queue.try_put(_mastery("B", 0.5, 1))
    writer.drain_and_process()
    assert calls["n"] == 2                       # retried twice (FakeClock — no real wait)
    assert repos["token_mastery"].get("B").mastery == 0.5
    assert writer.degraded is False


def test_retry_exhausted_marks_degraded_and_parks_pending(env, monkeypatch):
    queue, writer, repos = env

    def always_locked(intent):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(writer._applier, "apply", always_locked)
    queue.try_put(_mastery("C", 0.5, 1))
    writer.drain_and_process()
    assert writer.degraded is True
    assert len(writer.pending) >= 1             # parked in pending-retry slot (HLD §17)
