"""Bounded queues + CRITICAL reservation + interrupt channel (LLD §4, Rules L8/L14)."""
from core.dto import EventDTO, InterruptSignalDTO
from core.enums import EventPriority, EventType, PutResult
from infrastructure.queues import BoundedQueue, InterruptChannel, PriorityEventQueue


def _evt(priority: EventPriority, key=None, etype=EventType.METRICS) -> EventDTO:
    return EventDTO(
        event_id="e",
        event_type=etype,
        priority=priority,
        payload={},
        created_at_ms=0,
        coalesce_key=key,
    )


# ── BoundedQueue ──────────────────────────────────────────────────────────────
def test_bounded_drop_oldest():
    q: BoundedQueue[int] = BoundedQueue(capacity=2, drop_oldest=True)
    assert q.try_put(1) is PutResult.ACCEPTED
    assert q.try_put(2) is PutResult.ACCEPTED
    assert q.try_put(3) is PutResult.DROPPED_OLDEST   # fresh > stale (Audio Queue policy)
    assert q.get() == 2
    assert q.get() == 3


def test_bounded_reject_when_full_without_drop():
    q: BoundedQueue[int] = BoundedQueue(capacity=2, drop_oldest=False)
    q.try_put(1)
    q.try_put(2)
    assert q.try_put(3) is PutResult.REJECTED


def test_bounded_get_timeout_returns_none():
    q: BoundedQueue[int] = BoundedQueue(capacity=1)
    assert q.get(timeout_ms=1) is None


# ── PriorityEventQueue (Rules L8/L14) ────────────────────────────────────────
def test_soft_region_hard_cap_even_if_total_free():
    q = PriorityEventQueue(total_capacity=256, critical_reserved=64)  # soft cap = 192
    for _ in range(192):
        assert q.try_put(_evt(EventPriority.SOFT)) is PutResult.ACCEPTED
    # SOFT rejected though total (192) < 256 — reserved CRITICAL slots are real (Rule L14)
    assert q.try_put(_evt(EventPriority.SOFT)) is PutResult.REJECTED
    soft, crit, total = q.counts()
    assert (soft, crit) == (192, 0)


def test_critical_uses_reserved_region():
    q = PriorityEventQueue(total_capacity=256, critical_reserved=64)
    for _ in range(192):
        q.try_put(_evt(EventPriority.SOFT))
    for _ in range(64):
        assert q.try_put(_evt(EventPriority.CRITICAL, etype=EventType.DEVICE_FAILURE)) is PutResult.ACCEPTED
    soft, crit, total = q.counts()
    assert (crit, total) == (64, 256)
    # invariant holds
    assert soft <= 192 and crit <= 64 and total <= 256


def test_critical_full_coalesces_by_key_else_rejects():
    q = PriorityEventQueue(total_capacity=4, critical_reserved=2)
    q.try_put(_evt(EventPriority.CRITICAL, key="A", etype=EventType.TOKEN_MASTERED))
    q.try_put(_evt(EventPriority.CRITICAL, key="B", etype=EventType.TOKEN_MASTERED))
    # region full: same key coalesces, new key rejected (Rule L8)
    assert q.try_put(_evt(EventPriority.CRITICAL, key="A", etype=EventType.TOKEN_MASTERED)) is PutResult.COALESCED
    assert q.try_put(_evt(EventPriority.CRITICAL, key="C", etype=EventType.TOKEN_MASTERED)) is PutResult.REJECTED


def test_critical_drained_before_soft():
    q = PriorityEventQueue(total_capacity=10, critical_reserved=5)
    q.try_put(_evt(EventPriority.SOFT, etype=EventType.METRICS))
    q.try_put(_evt(EventPriority.CRITICAL, etype=EventType.DEVICE_FAILURE))
    assert q.get().priority is EventPriority.CRITICAL    # priority-aware


# ── InterruptChannel (Rule 38) ───────────────────────────────────────────────
def test_interrupt_channel_lifecycle():
    ic = InterruptChannel()
    assert not ic.is_set()
    ic.set(InterruptSignalDTO(source="ESC", requested_at_ms=0))
    assert ic.is_set()
    assert ic.poll().source == "ESC"
    ic.clear()
    assert not ic.is_set()
    assert ic.poll() is None
