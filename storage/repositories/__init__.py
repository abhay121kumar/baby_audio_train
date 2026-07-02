"""Repository implementations (Rule 26 — DB access only via repositories).

Each repo holds a sqlite3 connection (the single writer for write paths). Repos do NOT
commit — the DBWriter commits per batch (transaction boundary). Enums are persisted as
.value (Rule I2) via _ev().
"""
from __future__ import annotations

import sqlite3
from collections import Counter
from enum import Enum
from typing import Any

from core.dto import AcousticTemplateDTO, TokenMasteryDTO
from core.enums import FeatureType


def _ev(x: Any) -> Any:
    """Persist enum .value, never .name (Rule I2)."""
    return x.value if isinstance(x, Enum) else x


class _Repo:
    """Base: accepts a sqlite connection OR a thread-local connection getter (callable).

    `_c` resolves the connection on every use, so repos created on the main thread but used on
    a worker thread (ChildBrain T1, LearningEngine T4, DBWriter T5) each get THEIR OWN connection
    (fixes the cross-thread sqlite3 ProgrammingError).
    """

    def __init__(self, conn: Any) -> None:
        self._src = conn

    @property
    def _c(self) -> Any:
        # NOTE: sqlite3.Connection is itself callable, so discriminate by type, not callable().
        return self._src if isinstance(self._src, sqlite3.Connection) else self._src()


class TokenMasteryRepo(_Repo):
    def get(self, token: str) -> TokenMasteryDTO | None:
        row = self._c.execute(
            "SELECT token, mastery, attempts, successes, alpha, last_seen_ms "
            "FROM token_mastery WHERE token=?",
            (token,),
        ).fetchone()
        if row is None:
            return None
        return TokenMasteryDTO(
            token=row["token"], mastery=row["mastery"], attempts=row["attempts"],
            successes=row["successes"], alpha=row["alpha"], last_seen_ms=row["last_seen_ms"],
        )

    def upsert(self, dto: TokenMasteryDTO) -> None:
        self._c.execute(
            "INSERT INTO token_mastery"
            "(token, mastery, attempts, successes, alpha, last_seen_ms, updated_ms) "
            "VALUES(?,?,?,?,?,?,?) "
            "ON CONFLICT(token) DO UPDATE SET "
            "mastery=excluded.mastery, attempts=excluded.attempts, "
            "successes=excluded.successes, alpha=excluded.alpha, "
            "last_seen_ms=excluded.last_seen_ms, updated_ms=excluded.updated_ms",
            (dto.token, dto.mastery, dto.attempts, dto.successes, dto.alpha,
             dto.last_seen_ms, dto.last_seen_ms),
        )


class AcousticMemoryRepo(_Repo):
    def list_for_token(self, token: str) -> list[AcousticTemplateDTO]:
        rows = self._c.execute(
            "SELECT template_id, token_id, feature_type, feature_version, vector_blob, "
            "quality_score, role, created_ms FROM acoustic_memory WHERE token_id=?",
            (token,),
        ).fetchall()
        return [
            AcousticTemplateDTO(
                template_id=r["template_id"], token_id=r["token_id"],
                feature_type=FeatureType(r["feature_type"]),
                feature_version=r["feature_version"], vector_blob=r["vector_blob"],
                quality_score=r["quality_score"], role=r["role"], created_at_ms=r["created_ms"],
            )
            for r in rows
        ]

    def upsert_bounded(self, dto: AcousticTemplateDTO, max_n: int) -> None:
        """Insert/replace, then enforce ≤ max_n with role-aware eviction (LLD §10.4, RGS §17).

        DB-level safety net: protects unique roles, else evicts lowest quality_score. The
        finer DTW-diversity decision is made upstream in LearningEngine (Phase 4C).
        """
        self._c.execute(
            "INSERT OR REPLACE INTO acoustic_memory"
            "(template_id, token_id, feature_type, feature_version, vector_blob, "
            "quality_score, role, created_ms) VALUES(?,?,?,?,?,?,?,?)",
            (dto.template_id, dto.token_id, _ev(dto.feature_type), dto.feature_version,
             dto.vector_blob, dto.quality_score, dto.role, dto.created_at_ms),
        )
        rows = self._c.execute(
            "SELECT template_id, role, quality_score FROM acoustic_memory WHERE token_id=?",
            (dto.token_id,),
        ).fetchall()
        if len(rows) <= max_n:
            return
        role_counts = Counter(r["role"] for r in rows)
        # prefer evicting from roles with duplicates (role_unique=False sorts first), lowest quality
        victim = min(rows, key=lambda r: (role_counts[r["role"]] == 1, r["quality_score"]))
        self._c.execute("DELETE FROM acoustic_memory WHERE template_id=?", (victim["template_id"],))

    def upsert_by_style(self, dto: AcousticTemplateDTO) -> None:
        """Strict 1-template-per-style (anti-poisoning, training/lock harness).

        Each (token_id, role=style) keeps EXACTLY ONE template: retrying a style OVERWRITES its slot
        rather than appending. So N bad QUIET retries can never evict the good NORMAL/LOUD/etc. — a
        locked letter ends up with exactly one template per style. (`role` column is the style key.)
        """
        self._c.execute(
            "DELETE FROM acoustic_memory WHERE token_id=? AND role=?",
            (dto.token_id, dto.role),
        )
        self._c.execute(
            "INSERT INTO acoustic_memory"
            "(template_id, token_id, feature_type, feature_version, vector_blob, "
            "quality_score, role, created_ms) VALUES(?,?,?,?,?,?,?,?)",
            (dto.template_id, dto.token_id, _ev(dto.feature_type), dto.feature_version,
             dto.vector_blob, dto.quality_score, dto.role, dto.created_at_ms),
        )


class CorrectionsLogRepo(_Repo):
    """Append-only — NEVER coalesced (HLD §17)."""

    def append(self, payload: dict) -> None:
        self._c.execute(
            "INSERT INTO corrections_log"
            "(ts_ms, predicted, correct_token, confidence, severity, status, session_id) "
            "VALUES(?,?,?,?,?,?,?)",
            (payload.get("ts_ms"), payload.get("predicted"), payload.get("correct_token"),
             payload.get("confidence"), _ev(payload.get("severity")),
             _ev(payload.get("status")), payload.get("session_id")),
        )

    def count(self) -> int:
        return self._c.execute("SELECT COUNT(*) AS n FROM corrections_log").fetchone()["n"]


class ChildStateRepo(_Repo):
    def load(self) -> dict:
        import json
        row = self._c.execute(
            "SELECT current_stage, emotional_ctx, checkpoint FROM child_state WHERE id=1"
        ).fetchone()
        if row is None:
            return {}
        return {
            "current_stage": row["current_stage"],
            "emotional_ctx": json.loads(row["emotional_ctx"]) if row["emotional_ctx"] else {},
            "checkpoint": json.loads(row["checkpoint"]) if row["checkpoint"] else {},
        }

    def checkpoint(self, state: dict) -> None:
        import json
        self._c.execute(
            "INSERT INTO child_state(id, current_stage, emotional_ctx, checkpoint, updated_ms) "
            "VALUES(1,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
            "current_stage=excluded.current_stage, emotional_ctx=excluded.emotional_ctx, "
            "checkpoint=excluded.checkpoint, updated_ms=excluded.updated_ms",
            (state.get("current_stage", "stage1"),
             json.dumps(state.get("emotional_ctx", {})),
             json.dumps(state.get("checkpoint", {})),
             state.get("updated_ms", 0)),
        )


class SessionHistoryRepo(_Repo):
    def start(self, session_id: str, started_ms: int) -> None:
        self._c.execute(
            "INSERT OR IGNORE INTO session_history(session_id, started_ms) VALUES(?,?)",
            (session_id, started_ms),
        )

    def finalize(self, session_id: str, ended_ms: int, summary: str, stats: dict) -> None:
        import json
        self._c.execute(
            "UPDATE session_history SET ended_ms=?, summary=?, stats=? WHERE session_id=?",
            (ended_ms, summary, json.dumps(stats), session_id),
        )


class ConfusionRepo(_Repo):
    def neighbors(self, token: str) -> list[tuple[str, float]]:
        rows = self._c.execute(
            "SELECT token_b, weight FROM token_confusion WHERE token_a=?", (token,)
        ).fetchall()
        return [(r["token_b"], r["weight"]) for r in rows]

    def upsert(self, token_a: str, token_b: str, weight: float, ts_ms: int) -> None:
        self._c.execute(
            "INSERT INTO token_confusion(token_a, token_b, weight, updated_ms) VALUES(?,?,?,?) "
            "ON CONFLICT(token_a, token_b) DO UPDATE SET weight=excluded.weight, "
            "updated_ms=excluded.updated_ms",
            (token_a, token_b, weight, ts_ms),
        )
