"""Repository round-trips against real SQLite (Rule 26/59, RGS §17)."""
import pytest

from core.dto import AcousticTemplateDTO, TokenMasteryDTO
from core.enums import CorrectionStatus, ErrorSeverity, FeatureType
from storage.connection import SqliteDatabase
from storage.repositories import (
    AcousticMemoryRepo,
    CorrectionsLogRepo,
    TokenMasteryRepo,
)


@pytest.fixture()
def conn(tmp_path):
    db = SqliteDatabase(str(tmp_path / "baby.db"))
    c = db.writer_connection()
    try:
        yield c
    finally:
        db.close()


def test_wal_mode_active(conn):
    mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() == "wal"


def test_token_mastery_roundtrip_and_upsert(conn):
    repo = TokenMasteryRepo(conn)
    assert repo.get("A") is None
    repo.upsert(TokenMasteryDTO("A", 0.5, 3, 2, 0.3, 1000))
    conn.commit()
    got = repo.get("A")
    assert got is not None and got.mastery == 0.5 and got.attempts == 3
    repo.upsert(TokenMasteryDTO("A", 0.7, 4, 3, 0.3, 2000))
    conn.commit()
    assert repo.get("A").mastery == 0.7


def _tmpl(tid: str, role: str, q: float) -> AcousticTemplateDTO:
    return AcousticTemplateDTO(tid, "A", FeatureType.MFCC, 1, b"x", q, role, 0)


def test_acoustic_bounded_n5_role_aware_eviction(conn):
    TokenMasteryRepo(conn).upsert(TokenMasteryDTO("A", 0.0, 0, 0, 0.3, 0))
    conn.commit()
    ac = AcousticMemoryRepo(conn)
    roles = ["normal", "fast", "emphasized", "soft", "recent_best"]
    for i, role in enumerate(roles):
        ac.upsert_bounded(_tmpl(f"t{i}", role, 0.5 + i * 0.1), 5)
    conn.commit()
    assert len(ac.list_for_token("A")) == 5

    # 6th: duplicate role "normal", low quality → evict the duplicated-role lowest quality (t0)
    ac.upsert_bounded(_tmpl("t5", "normal", 0.55), 5)
    conn.commit()
    ids = {t.template_id for t in ac.list_for_token("A")}
    assert len(ids) == 5
    assert "t0" not in ids and "t5" in ids        # unique roles protected; lowest dup evicted


def test_acoustic_upsert_by_style_one_per_style(conn):
    # anti-poisoning: 4 QUIET retries -> exactly ONE quiet slot (last wins); other styles untouched
    TokenMasteryRepo(conn).upsert(TokenMasteryDTO("a", 0.0, 0, 0, 0.3, 0))
    conn.commit()
    ac = AcousticMemoryRepo(conn)
    for i in range(4):
        ac.upsert_by_style(AcousticTemplateDTO(f"q{i}", "a", FeatureType.MFCC, 3, bytes([i]), 0.5, "quiet", i))
    conn.commit()
    quiet = [t for t in ac.list_for_token("a") if t.role == "quiet"]
    assert len(quiet) == 1                       # 4 retries -> still ONE quiet template
    assert quiet[0].vector_blob == bytes([3])    # last write wins

    ac.upsert_by_style(AcousticTemplateDTO("n0", "a", FeatureType.MFCC, 3, b"N", 0.5, "normal", 0))
    conn.commit()
    roles = sorted(t.role for t in ac.list_for_token("a"))
    assert roles == ["normal", "quiet"]          # exactly one per style, quiet not poisoned by retries


def test_corrections_log_append(conn):
    repo = CorrectionsLogRepo(conn)
    repo.append({
        "ts_ms": 1, "predicted": "E", "correct_token": "A", "confidence": 0.9,
        "severity": ErrorSeverity.MODERATE, "status": CorrectionStatus.VALID, "session_id": "s1",
    })
    conn.commit()
    assert repo.count() == 1
    # enum stored as stable lowercase .value (Rule I2)
    row = conn.execute("SELECT severity, status FROM corrections_log").fetchone()
    assert row["severity"] == "moderate" and row["status"] == "valid"
