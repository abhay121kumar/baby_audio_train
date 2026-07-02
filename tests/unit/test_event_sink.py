"""QueueEventSink overflow handling (Rules L8/L14)."""
from core.dto import EventDTO
from core.enums import EventPriority, EventType, PutResult
from infrastructure.events import QueueEventSink
from infrastructure.queues import PriorityEventQueue


def _evt(priority, etype=EventType.METRICS, key=None) -> EventDTO:
    return EventDTO("e", etype, priority, {}, 0, coalesce_key=key)


def test_accepts_within_capacity():
    sink = QueueEventSink(PriorityEventQueue(10, 5))
    assert sink.emit(_evt(EventPriority.SOFT)) is PutResult.ACCEPTED


def test_soft_drop_counted_when_full():
    q = PriorityEventQueue(total_capacity=4, critical_reserved=2)   # soft cap = 2
    sink = QueueEventSink(q)
    for _ in range(2):
        sink.emit(_evt(EventPriority.SOFT))
    assert sink.emit(_evt(EventPriority.SOFT)) is PutResult.REJECTED
    assert sink.dropped_soft == 1
    assert sink.dropped_critical == 0


def test_critical_drop_triggers_escalation_callback():
    q = PriorityEventQueue(total_capacity=4, critical_reserved=2)   # crit cap = 2
    escalated = []
    sink = QueueEventSink(q, on_critical_drop=lambda e: escalated.append(e))
    for _ in range(2):
        sink.emit(_evt(EventPriority.CRITICAL, EventType.DEVICE_FAILURE))
    # region full, no coalesce key → rejected → escalation fires (Rule L8)
    assert sink.emit(_evt(EventPriority.CRITICAL, EventType.DEVICE_FAILURE)) is PutResult.REJECTED
    assert sink.dropped_critical == 1
    assert len(escalated) == 1
