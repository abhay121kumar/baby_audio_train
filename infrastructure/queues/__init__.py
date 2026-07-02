"""Bounded queue implementations (LLD §4, Rules L8/L14/L15).

- BoundedQueue: generic bounded FIFO; optional drop-oldest (Audio Queue).
- PriorityEventQueue: CRITICAL region reserved (Rule L14), non-blocking producer (Rule L8),
  CRITICAL drained before SOFT.
- InterruptChannel: dedicated interrupt signal (Rule 38) — NOT one of the 3 queues.

Capacities are set at construction and never change at runtime (Rule L15).
Standard library only.
"""
from __future__ import annotations

import threading
from collections import deque
from typing import Generic, TypeVar

from core.dto import EventDTO, InterruptSignalDTO
from core.enums import EventPriority, PutResult

T = TypeVar("T")


class BoundedQueue(Generic[T]):
    """Thread-safe bounded FIFO. `drop_oldest=True` implements the Audio Queue policy."""

    def __init__(self, capacity: int, drop_oldest: bool = False) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        self._capacity = capacity
        self._drop_oldest = drop_oldest
        self._dq: deque[T] = deque()
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._closed = False

    def try_put(self, item: T) -> PutResult:
        with self._lock:
            if self._closed:
                return PutResult.REJECTED
            if len(self._dq) >= self._capacity:
                if self._drop_oldest:
                    self._dq.popleft()
                    self._dq.append(item)
                    self._not_empty.notify()
                    return PutResult.DROPPED_OLDEST
                return PutResult.REJECTED
            self._dq.append(item)
            self._not_empty.notify()
            return PutResult.ACCEPTED

    def put(self, item: T, timeout_ms: int | None = None) -> bool:
        # Non-blocking producer (hot-path safe). timeout_ms reserved for future use.
        return self.try_put(item) in (
            PutResult.ACCEPTED,
            PutResult.DROPPED_OLDEST,
            PutResult.COALESCED,
        )

    def get(self, timeout_ms: int | None = None) -> T | None:
        with self._not_empty:
            if not self._dq and not self._closed:
                self._not_empty.wait(None if timeout_ms is None else timeout_ms / 1000.0)
            if not self._dq:
                return None
            return self._dq.popleft()

    def qsize(self) -> int:
        with self._lock:
            return len(self._dq)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._not_empty.notify_all()


class PriorityEventQueue:
    """Priority-aware Event Queue with a hard CRITICAL reservation (Rules L8/L14).

    Invariant: soft_count <= soft_cap  AND  critical_count <= critical_reserved
               AND total <= total_capacity.
    SOFT is rejected once the SOFT region is full even if total < capacity, so the
    reserved CRITICAL slots are real, not conceptual.
    """

    def __init__(self, total_capacity: int = 256, critical_reserved: int = 64) -> None:
        if not 0 < critical_reserved < total_capacity:
            raise ValueError("require 0 < critical_reserved < total_capacity")
        self._total_cap = total_capacity
        self._crit_cap = critical_reserved
        self._soft_cap = total_capacity - critical_reserved
        self._crit: deque[EventDTO] = deque()
        self._soft: deque[EventDTO] = deque()
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._closed = False

    def try_put(self, event: EventDTO) -> PutResult:
        with self._lock:
            if self._closed:
                return PutResult.REJECTED

            if event.priority == EventPriority.CRITICAL:
                if len(self._crit) < self._crit_cap:
                    self._crit.append(event)
                    self._not_empty.notify()
                    return PutResult.ACCEPTED
                # CRITICAL region full: coalesce duplicate by key, else reject (Rule L8).
                if event.coalesce_key is not None:
                    for i, existing in enumerate(self._crit):
                        if existing.coalesce_key == event.coalesce_key:
                            self._crit[i] = event
                            return PutResult.COALESCED
                return PutResult.REJECTED  # caller escalates health=DEGRADED (Rule L8)

            # SOFT
            if len(self._soft) < self._soft_cap:
                self._soft.append(event)
                self._not_empty.notify()
                return PutResult.ACCEPTED
            return PutResult.REJECTED      # drop SOFT (Rule L14)

    def put(self, item: EventDTO, timeout_ms: int | None = None) -> bool:
        return self.try_put(item) in (PutResult.ACCEPTED, PutResult.COALESCED)

    def get(self, timeout_ms: int | None = None) -> EventDTO | None:
        with self._not_empty:
            if not self._crit and not self._soft and not self._closed:
                self._not_empty.wait(None if timeout_ms is None else timeout_ms / 1000.0)
            if self._crit:                  # CRITICAL drained first
                return self._crit.popleft()
            if self._soft:
                return self._soft.popleft()
            return None

    def counts(self) -> tuple[int, int, int]:
        """(soft_count, critical_count, total)."""
        with self._lock:
            return len(self._soft), len(self._crit), len(self._soft) + len(self._crit)

    def qsize(self) -> int:
        s, c, total = self.counts()
        return total

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._not_empty.notify_all()


class InterruptChannel:
    """Dedicated interrupt signal (Rule 38). Implements contracts.InterruptHandle.

    Ownership (Rule L13): for the main interrupt, the listener (T7) sets it and T1 clears
    it on the state boundary. For `critical_pending`, only T3 sets and only T1 clears.
    """

    def __init__(self) -> None:
        self._event = threading.Event()
        self._signal: InterruptSignalDTO | None = None
        self._lock = threading.Lock()

    def set(self, signal: InterruptSignalDTO) -> None:
        with self._lock:
            self._signal = signal
        self._event.set()

    def is_set(self) -> bool:
        return self._event.is_set()

    def poll(self) -> InterruptSignalDTO | None:
        with self._lock:
            return self._signal

    def clear(self) -> None:
        with self._lock:
            self._signal = None
        self._event.clear()
