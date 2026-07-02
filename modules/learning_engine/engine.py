"""LearningEngine — cold-lane learning (LLD §8.6, HLD §6.6/§15).

Consumes validated-correction events, computes symbolic updates with the pure-domain math,
and emits semantic PersistenceIntentDTOs. It NEVER:
  - parses raw language (Rule 61 — that is CorrectionParser; it reads a structured payload),
  - touches SQL (Rule 53 — emits intents),
  - blocks the hot path (cold lane only).

Updates are atomic per event (Rule I11): all intents are computed into locals first; if any
computation fails, NOTHING is emitted (no divergence between memory layers).

Depends only on contracts + domain + config (Rule I1/DIP). uuid/std-lib only.
"""
from __future__ import annotations

import uuid
from collections import OrderedDict
from typing import Any

from config import LearningConfig
from core.contracts import IConfusionRepo, IQueue, ITokenMasteryRepo
from core.domain.forgetting import apply_forgetting
from core.domain.mastery import mastery_update
from core.dto import EventDTO, LearningMetricsDTO, PersistenceIntentDTO, TokenMasteryDTO
from core.enums import ErrorSeverity, EventType, PersistOp


class LearningEngine:
    def __init__(
        self,
        *,
        event_queue: IQueue,
        persistence_queue: IQueue,
        token_reader: ITokenMasteryRepo,
        confusion_reader: IConfusionRepo | None,
        clock: Any,
        cfg: LearningConfig | None = None,
        max_batch: int = 128,
        dedup_cache_size: int = 256,         # Rule I13
    ) -> None:
        self._events = event_queue
        self._persistence = persistence_queue
        self._token_reader = token_reader
        self._confusion_reader = confusion_reader
        self._clock = clock
        self._cfg = cfg or LearningConfig()
        self._max_batch = max_batch
        self._dedup_size = dedup_cache_size
        self._seen: OrderedDict[str, None] = OrderedDict()
        self._processed_events = 0
        self._failed_events = 0
        self._duplicate_events = 0
        self._stopped = False

    @property
    def failed_events(self) -> int:
        return self._failed_events

    def metrics(self) -> LearningMetricsDTO:     # Rule I14 — observable
        return LearningMetricsDTO(
            processed_events=self._processed_events,
            failed_events=self._failed_events,
            duplicate_events=self._duplicate_events,
        )

    # ── consumption (T4) ─────────────────────────────────────────────────────
    def run(self) -> None:
        while not self._stopped:
            event = self._events.get(timeout_ms=200)
            if event is not None:
                self.handle_event(event)

    def stop(self) -> None:
        self._stopped = True

    def process_pending(self) -> int:
        """Drain + handle currently-queued events (flush/test helper). Returns count."""
        count = 0
        while count < self._max_batch:
            event = self._events.get(timeout_ms=0)
            if event is None:
                break
            self.handle_event(event)
            count += 1
        return count

    def handle_event(self, event: EventDTO) -> None:
        # Cold lane is selective — it only learns from validated corrections (HLD §15, Rule 2).
        if event.event_type is not EventType.CORRECTION_VALIDATED:
            return
        if event.event_id in self._seen:        # Rule I13 — ignore replays/retries
            self._duplicate_events += 1
            return
        self._learn_from_correction(event)

    # ── learning (atomic per event — Rule I11) ───────────────────────────────
    def _learn_from_correction(self, event: EventDTO) -> None:
        try:
            intents = self._compute_correction_intents(event.payload)
        except Exception:                       # compute fully or not at all — no partial emit
            self._failed_events += 1
            return                              # NOT remembered → a genuine retry can still apply
        for intent in intents:                  # commit: emit the whole set together
            self._persistence.put(intent)
        self._remember(event.event_id)
        self._processed_events += 1

    def _remember(self, event_id: str) -> None:
        self._seen[event_id] = None
        if len(self._seen) > self._dedup_size:
            self._seen.popitem(last=False)      # bounded LRU

    def _compute_correction_intents(self, payload: dict) -> list[PersistenceIntentDTO]:
        token = payload["correct_token"]
        predicted = payload.get("predicted_token")
        confidence = float(payload.get("confidence", 0.5))
        severity = payload["severity"]
        if not isinstance(severity, ErrorSeverity):
            severity = ErrorSeverity(severity)
        now = self._clock.now_ms()

        current = self._token_reader.get(token)
        old_mastery = current.mastery if current else 0.0
        attempts = (current.attempts if current else 0) + 1
        successes = current.successes if current else 0   # a correction is a FAILURE → no +success

        # EMA with X=0 (failure) → mastery drops so the token gets more practice (RGS §6/§8)
        new_mastery, alpha = mastery_update(
            old_mastery, success=False, confidence=confidence, severity=severity, cfg=self._cfg
        )
        intents = [self._mastery_intent(
            TokenMasteryDTO(token, new_mastery, attempts, successes, alpha, now), now
        )]

        # Confusion map: predicted token was confused with the correct one (RGS §9)
        if predicted and predicted != token:
            old_weight = 0.0
            if self._confusion_reader is not None:
                old_weight = dict(self._confusion_reader.neighbors(predicted)).get(token, 0.0)
            new_weight = min(1.0, old_weight + self._cfg.confusion_increment)
            intents.append(self._confusion_intent(predicted, token, new_weight, now))
        return intents

    # ── decay sweep (off hot path; triggered by a periodic sweep, not per utterance) ──
    def decay_intent(
        self, dto: TokenMasteryDTO, now_ms: int, neighbors: list[tuple[str, float]] | None = None
    ) -> PersistenceIntentDTO:
        dt = now_ms - dto.last_seen_ms
        decayed = apply_forgetting(
            dto.mastery, dt, neighbors or [], self._cfg.lambda_time, self._cfg.lambda_interference
        )
        return self._mastery_intent(
            TokenMasteryDTO(dto.token, decayed, dto.attempts, dto.successes, dto.alpha, now_ms), now_ms
        )

    # ── intent builders (semantic, not SQL — Rule 53) ────────────────────────
    def _mastery_intent(self, dto: TokenMasteryDTO, now: int) -> PersistenceIntentDTO:
        return PersistenceIntentDTO(
            version=1, op=PersistOp.UPDATE_TOKEN_MASTERY,
            payload={"token": dto.token, "mastery": dto.mastery, "attempts": dto.attempts,
                     "successes": dto.successes, "alpha": dto.alpha, "last_seen_ms": dto.last_seen_ms},
            intent_id=uuid.uuid4().hex, coalescible=True, created_at_ms=now,
            coalesce_key=f"{PersistOp.UPDATE_TOKEN_MASTERY.value}:{dto.token}",
        )

    def _confusion_intent(self, a: str, b: str, weight: float, now: int) -> PersistenceIntentDTO:
        return PersistenceIntentDTO(
            version=1, op=PersistOp.UPSERT_CONFUSION,
            payload={"token_a": a, "token_b": b, "weight": weight, "ts_ms": now},
            intent_id=uuid.uuid4().hex, coalescible=True, created_at_ms=now,
            coalesce_key=f"{PersistOp.UPSERT_CONFUSION.value}:{a}:{b}",
        )
