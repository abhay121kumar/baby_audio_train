"""FakeClock determinism (Rule T10/T12)."""
from infrastructure.clock import FakeClock


def test_fake_clock_starts_at_value():
    c = FakeClock(1000)
    assert c.now_ms() == 1000
    assert c.monotonic_ms() == 1000


def test_advance_moves_time():
    c = FakeClock(0)
    c.advance(500)
    assert c.now_ms() == 500


def test_sleep_advances_virtually_no_real_wait():
    c = FakeClock(1000)
    c.sleep_ms(250)
    assert c.now_ms() == 1250
    assert c.monotonic_ms() == 1250
