"""DBWriter (T5) — single writer, coalesce + batch + retry (Rule 59, HLD §7.1/§17).

- coalesce(): keep last write per coalesce_key for coalescible intents; event-history
  intents (corrections_log, session_history) are never coalesced.
- is_retryable_sqlite_error(): Rule I4 — the one place retryability is decided.
- IntentApplier: routes a PersistenceIntentDTO.op to the right repository (Rule 26).
- DBWriter: drains the Persistence Queue in bounded batches (Rule I5), applies each batch in
  one transaction, retries on transient lock/busy, and parks failures in a bounded
  pending-retry slot with merge semantics (Rule I6) → health DEGRADED (HLD §17).
"""
from __future__ import annotations

import sqlite3
import threading
from typing import Any

from core.dto import AcousticTemplateDTO, PersistenceIntentDTO, TokenMasteryDTO
from core.enums import FeatureType, PersistOp


def coalesce(batch: list[PersistenceIntentDTO]) -> list[PersistenceIntentDTO]:
    """Drop superseded coalescible intents; preserve order; keep all non-coalescible."""
    last_index: dict[str, int] = {}
    for i, intent in enumerate(batch):
        if intent.coalescible and intent.coalesce_key is not None:
            last_index[intent.coalesce_key] = i
    result: list[PersistenceIntentDTO] = []
    for i, intent in enumerate(batch):
        if (
            intent.coalescible
            and intent.coalesce_key is not None
            and last_index[intent.coalesce_key] != i
        ):
            continue  # a later write to the same key supersedes this one
        result.append(intent)
    return result


def is_retryable_sqlite_error(exc: BaseException) -> bool:
    """Rule I4 — centralized transient-error classifier (no brittle ad-hoc matching)."""
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


class IntentApplier:
    """Routes semantic intents to repositories (Rule 53/26)."""

    def __init__(self, repos: dict[str, Any]) -> None:
        self.token = repos["token_mastery"]
        self.acoustic = repos["acoustic_memory"]
        self.corrections = repos["corrections_log"]
        self.child_state = repos["child_state"]
        self.session_history = repos["session_history"]
        self.confusion = repos["confusion"]

    def apply(self, intent: PersistenceIntentDTO) -> None:
        op, p = intent.op, intent.payload
        if op is PersistOp.UPDATE_TOKEN_MASTERY:
            self.token.upsert(TokenMasteryDTO(
                token=p["token"], mastery=p["mastery"], attempts=p["attempts"],
                successes=p["successes"], alpha=p["alpha"], last_seen_ms=p["last_seen_ms"],
            ))
        elif op is PersistOp.UPSERT_ACOUSTIC_TEMPLATE:
            ft = p["feature_type"]
            dto = AcousticTemplateDTO(
                template_id=p["template_id"], token_id=p["token_id"],
                feature_type=ft if isinstance(ft, FeatureType) else FeatureType(ft),
                feature_version=p["feature_version"], vector_blob=p["vector_blob"],
                quality_score=p["quality_score"], role=p["role"],
                created_at_ms=p["created_at_ms"],
            )
            self.acoustic.upsert_bounded(dto, p.get("max_n", 5))
        elif op is PersistOp.INSERT_CORRECTION_LOG:
            self.corrections.append(p)
        elif op is PersistOp.UPDATE_CHILD_STATE:
            self.child_state.checkpoint(p)
        elif op is PersistOp.UPSERT_CONFUSION:
            self.confusion.upsert(p["token_a"], p["token_b"], p["weight"], p["ts_ms"])
        elif op is PersistOp.INSERT_SESSION_HISTORY:
            if p.get("finalize"):
                self.session_history.finalize(
                    p["session_id"], p["ended_ms"], p.get("summary", ""), p.get("stats", {}))
            else:
                self.session_history.start(p["session_id"], p["started_ms"])
        else:  # pragma: no cover - defensive
            raise ValueError(f"unknown PersistOp: {op}")


class DBWriter:
    def __init__(
        self,
        queue: Any,
        applier: IntentApplier,
        conn: Any,
        clock: Any,
        max_retries: int = 3,
        retry_backoff_ms: int = 50,
        max_batch: int = 128,          # Rule I5 — bounded transaction size
        pending_max: int = 1024,       # Rule I6 — bounded pending-retry slot
    ) -> None:
        self._queue = queue
        self._applier = applier
        self._conn_src = conn          # connection OR thread-local getter (resolved on the writer thread)
        self._clock = clock
        self._max_retries = max_retries
        self._retry_backoff_ms = retry_backoff_ms
        self._max_batch = max_batch
        self._pending_max = pending_max
        self._pending: list[PersistenceIntentDTO] = []
        self._degraded = False
        self._stop = threading.Event()

    def _conn(self) -> Any:
        # sqlite3.Connection is itself callable → discriminate by type, not callable().
        return self._conn_src if isinstance(self._conn_src, sqlite3.Connection) else self._conn_src()

    @property
    def degraded(self) -> bool:
        return self._degraded

    @property
    def pending(self) -> list[PersistenceIntentDTO]:
        return list(self._pending)

    def run(self) -> None:                         # T5 loop
        while not self._stop.is_set():
            first = self._queue.get(timeout_ms=200)
            if first is None:
                continue
            batch = [first, *self._drain_available(self._max_batch - 1)]
            self._process(batch)

    def stop(self) -> None:
        self._stop.set()

    def drain_and_process(self) -> int:
        """Process everything currently queued in bounded chunks (flush/test helper)."""
        total = 0
        while True:
            batch = self._drain_available(self._max_batch)
            if not batch:
                break
            self._process(batch)
            total += len(batch)
        return total

    def _drain_available(self, limit: int) -> list[PersistenceIntentDTO]:
        items: list[PersistenceIntentDTO] = []
        while len(items) < limit:
            it = self._queue.get(timeout_ms=0)
            if it is None:
                break
            items.append(it)
        return items

    def _process(self, batch: list[PersistenceIntentDTO]) -> None:
        intents = coalesce(self._pending + batch)
        self._pending = []
        for attempt in range(self._max_retries + 1):
            try:
                for intent in intents:
                    self._applier.apply(intent)
                self._conn().commit()
                self._degraded = False
                return
            except sqlite3.OperationalError as exc:
                self._conn().rollback()
                if not is_retryable_sqlite_error(exc) or attempt >= self._max_retries:
                    self._park(intents)
                    return
                self._clock.sleep_ms(self._retry_backoff_ms * (2 ** attempt))

    def _park(self, intents: list[PersistenceIntentDTO]) -> None:
        """Rule I6 — merge into pending: coalescibles last-wins per key, history appended; bounded."""
        merged = coalesce(self._pending + intents)
        if len(merged) > self._pending_max:
            merged = merged[-self._pending_max:]     # bounded; oldest dropped under sustained failure
        self._pending = merged
        self._degraded = True                         # → health DEGRADED (Rule 60)
