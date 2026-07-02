"""AudioSupervisor device lifecycle + backoff (LLD §8.8, RGS §24, Rules L13/I26)."""
from core.dto import EventDTO
from core.enums import EventType
from infrastructure.clock import FakeClock
from infrastructure.queues import InterruptChannel
from modules.audio_supervisor import AudioSupervisor


class FakeDevice:
    def __init__(self, recover_after: int):
        self.recover_after = recover_after          # succeed on the Nth try_reconnect (1-based)
        self.calls = 0

    def try_reconnect(self) -> bool:
        self.calls += 1
        return self.calls >= self.recover_after


class CollectingSink:
    def __init__(self):
        self.events: list[EventDTO] = []

    def emit(self, event):
        self.events.append(event)


def _build(recover_after):
    clock = FakeClock(0)
    sink = CollectingSink()
    crit = InterruptChannel()
    sup = AudioSupervisor(device=FakeDevice(recover_after), events=sink,
                          critical_pending=crit, clock=clock)
    return sup, sink, crit, clock


def _types(sink):
    return [e.event_type for e in sink.events]


def test_failure_emits_event_and_sets_critical_pending():
    sup, sink, crit, _ = _build(recover_after=1)
    sup.on_device_failure()
    assert EventType.DEVICE_FAILURE in _types(sink)
    assert crit.is_set()                            # Rule L13 — only T3 sets it
    assert sup.reconnecting is True


def test_backoff_schedule_2_4_8_16():
    sup, sink, _, clock = _build(recover_after=99)   # never recovers
    sup.on_device_failure()
    # first retry scheduled 2 s out — too early at t=1.9 s
    clock.advance(1900)
    sup.tick()
    assert sup.attempt == 0                          # not yet attempted
    clock.advance(200)                               # t = 2.1 s
    sup.tick()
    assert sup.attempt == 1                          # attempt #1 at ~2 s
    clock.advance(4000)
    sup.tick()
    assert sup.attempt == 2                          # next at +4 s
    clock.advance(8000)
    sup.tick()
    assert sup.attempt == 3                          # +8 s
    clock.advance(16000)
    sup.tick()                                       # +16 s → 4th attempt exhausts schedule
    assert sup.reconnecting is False
    assert any(e.event_type is EventType.DEVICE_FAILURE and e.payload.get("recovery_failed")
               for e in sink.events)


def test_successful_reconnect_emits_recovered():
    sup, sink, _, clock = _build(recover_after=1)
    sup.on_device_failure()
    clock.advance(2000)
    sup.tick()
    assert sup.reconnecting is False
    assert EventType.DEVICE_RECOVERED in _types(sink)


def test_duplicate_failure_ignored_while_reconnecting():
    sup, sink, _, _ = _build(recover_after=99)
    sup.on_device_failure()
    sup.on_device_failure()                          # ignored — already handling
    assert _types(sink).count(EventType.DEVICE_FAILURE) == 1


def test_metrics_snapshot_observable():
    # Rule I28
    sup, _, _, _ = _build(recover_after=99)
    sup.on_device_failure("device_disconnect")
    m = sup.metrics()
    assert m.reconnecting is True
    assert m.retry_attempt == 0
    assert m.critical_pending is True
    assert m.last_failure_reason == "device_disconnect"


def test_jitter_disabled_by_default_is_exact():
    # Rule I27 — default deterministic
    sup, _, _, clock = _build(recover_after=99)
    sup.on_device_failure()
    assert sup.next_retry_at_ms == 2000             # base, no jitter


def test_jitter_within_ten_percent_when_enabled():
    from random import Random

    from config import SupervisorConfig
    from infrastructure.clock import FakeClock
    from infrastructure.queues import InterruptChannel
    from modules.audio_supervisor import AudioSupervisor

    sup = AudioSupervisor(
        device=FakeDevice(99), events=CollectingSink(), critical_pending=InterruptChannel(),
        clock=FakeClock(0), cfg=SupervisorConfig(jitter_ratio=0.1), rng=Random(1),
    )
    sup.on_device_failure()
    assert 1800 <= sup.next_retry_at_ms <= 2200      # base 2000 ±10%
