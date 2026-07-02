"""Clock adapters (IClock — Rule T10).

SystemClock is the only place wall-clock time is read (allowed in infrastructure).
FakeClock advances virtually for deterministic tests (Rule T12 — no wall-clock sleeps).
"""
from __future__ import annotations

import threading
import time


class SystemClock:
    """Production clock — the single sanctioned reader of wall-clock time."""

    def now_ms(self) -> int:
        return int(time.time() * 1000)

    def monotonic_ms(self) -> int:
        return int(time.monotonic() * 1000)

    def sleep_ms(self, ms: int) -> None:
        time.sleep(ms / 1000.0)


class FakeClock:
    """Deterministic clock for tests. `sleep_ms` advances virtual time (no real wait)."""

    def __init__(self, start_ms: int = 0) -> None:
        self._now = start_ms
        self._mono = start_ms
        self._lock = threading.Lock()

    def now_ms(self) -> int:
        with self._lock:
            return self._now

    def monotonic_ms(self) -> int:
        with self._lock:
            return self._mono

    def sleep_ms(self, ms: int) -> None:
        self.advance(ms)

    def advance(self, ms: int) -> None:
        with self._lock:
            self._now += ms
            self._mono += ms
