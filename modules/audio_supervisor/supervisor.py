"""AudioSupervisor (T3) — device-health lifecycle + reconnect backoff (LLD §8.8, HLD §7.2).

Owns the retry schedule EXCLUSIVELY (Rule I26): no adapter holds retry policy. On device
failure it emits a CRITICAL DEVICE_FAILURE event, sets `critical_pending` (only T3 sets it —
Rule L13), and schedules reconnects at 2/4/8/16 s (RGS §24). On success → DEVICE_RECOVERED;
on exhaustion → a recovery-failed DEVICE_FAILURE event (SessionManager maps this to health
FAILED / DEVICE_RECOVERY_FAILED, Rule 60).

Never runs inside the audio callback (HLD §7.2). Pure deps: contracts + dto + enums + config.
"""
from __future__ import annotations

import uuid
from random import Random
from typing import Any

from config import SupervisorConfig
from core.contracts import IEventSink, IRecoverableDevice, ISignalSetter
from core.dto import AudioSupervisorMetricsDTO, EventDTO, InterruptSignalDTO
from core.enums import EventType, priority_of


class AudioSupervisor:
    def __init__(
        self,
        *,
        device: IRecoverableDevice,
        events: IEventSink,
        critical_pending: ISignalSetter,
        clock: Any,
        cfg: SupervisorConfig | None = None,
        rng: Random | None = None,
    ) -> None:
        self._device = device
        self._events = events
        self._critical_pending = critical_pending
        self._clock = clock
        self._cfg = cfg or SupervisorConfig()
        self._rng = rng                         # for optional jitter (Rule I27)
        # Retry schedule state — owned here ONLY (Rule I26)
        self._reconnecting = False
        self._attempt = 0
        self._next_retry_at_ms = 0
        self._last_failure_reason: str | None = None

    @property
    def reconnecting(self) -> bool:
        return self._reconnecting

    @property
    def attempt(self) -> int:
        return self._attempt

    @property
    def next_retry_at_ms(self) -> int:
        return self._next_retry_at_ms

    def metrics(self) -> AudioSupervisorMetricsDTO:     # Rule I28
        return AudioSupervisorMetricsDTO(
            reconnecting=self._reconnecting,
            retry_attempt=self._attempt,
            critical_pending=self._critical_pending.is_set(),
            last_failure_reason=self._last_failure_reason,
        )

    def on_device_failure(self, reason: str = "device_error") -> None:
        if self._reconnecting:
            return                                  # already handling
        self._reconnecting = True
        self._attempt = 0
        self._last_failure_reason = reason
        self._schedule_next()
        self._critical_pending.set(                 # Rule L13 — only T3 sets it
            InterruptSignalDTO(source="device", requested_at_ms=self._clock.now_ms()))
        self._emit(EventType.DEVICE_FAILURE, {"reason": reason})

    def tick(self) -> None:
        """Driven periodically (T3 loop). Attempts a reconnect when the backoff elapses."""
        if not self._reconnecting:
            return
        if self._clock.monotonic_ms() < self._next_retry_at_ms:
            return
        if self._device.try_reconnect():
            self._reconnecting = False
            self._attempt = 0
            self._emit(EventType.DEVICE_RECOVERED, {})
            return
        self._attempt += 1
        if self._attempt >= len(self._cfg.backoff_ms_schedule):
            self._reconnecting = False              # exhausted (RGS §24)
            self._last_failure_reason = "device_recovery_failed"
            self._emit(EventType.DEVICE_FAILURE,
                       {"recovery_failed": True, "reason": "device_recovery_failed"})
            return
        self._schedule_next()

    # ── retry schedule (owned here — Rule I26; optional jitter — Rule I27) ────
    def _schedule_next(self) -> None:
        base = self._cfg.backoff_ms_schedule[self._attempt]
        delay = base
        if self._cfg.jitter_ratio > 0 and self._rng is not None:
            j = self._cfg.jitter_ratio
            delay = int(base * (1.0 + self._rng.uniform(-j, j)))
        self._next_retry_at_ms = self._clock.monotonic_ms() + delay

    def _emit(self, event_type: EventType, payload: dict) -> None:
        self._events.emit(EventDTO(
            event_id=uuid.uuid4().hex,
            event_type=event_type,
            priority=priority_of(event_type),
            payload=payload,
            created_at_ms=self._clock.now_ms(),
        ))
