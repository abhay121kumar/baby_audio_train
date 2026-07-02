"""QueueEventSink — IEventSink over the Event Queue (LLD §4, Rules L8/L14).

Producer-side handling of the non-blocking overflow policy: a rejected CRITICAL event
(CRITICAL region full) is surfaced via `on_critical_drop` so the owner can escalate health
to DEGRADED — emission itself never blocks (Rule L8). Dropped SOFT events are counted.

infrastructure → core only (Rule I3).
"""
from __future__ import annotations

from typing import Any, Callable

from core.dto import EventDTO
from core.enums import EventPriority, PutResult


class QueueEventSink:
    def __init__(self, queue: Any, on_critical_drop: Callable[[EventDTO], None] | None = None) -> None:
        self._queue = queue
        self._on_critical_drop = on_critical_drop
        self._dropped_critical = 0
        self._dropped_soft = 0

    def set_on_critical_drop(self, callback: Callable[[EventDTO], None]) -> None:
        self._on_critical_drop = callback

    @property
    def dropped_critical(self) -> int:
        return self._dropped_critical

    @property
    def dropped_soft(self) -> int:
        return self._dropped_soft

    def emit(self, event: EventDTO) -> PutResult:
        result = self._queue.try_put(event)          # non-blocking (Rule L8)
        if result is PutResult.REJECTED:
            if event.priority is EventPriority.CRITICAL:
                self._dropped_critical += 1
                if self._on_critical_drop is not None:
                    self._on_critical_drop(event)     # → health DEGRADED (systemic stall)
            else:
                self._dropped_soft += 1
        return result
