"""Session-state machine — legal/illegal transitions (LLD §12, RGS §25)."""
import pytest

from core.domain.transitions import assert_transition, is_legal
from core.enums import SessionState as S
from core.errors import IllegalTransitionError


def test_legal_examples():
    assert is_legal(S.BOOTING, S.LISTENING)
    assert is_legal(S.LISTENING, S.THINKING)
    assert is_legal(S.THINKING, S.SPEAKING)
    assert is_legal(S.SPEAKING, S.AWAITING_CORRECTION)     # Rule 64
    assert is_legal(S.AWAITING_CORRECTION, S.THINKING)     # Rule L9 lazy normal input
    assert is_legal(S.LISTENING, S.LISTENING)              # NOISE → stay


def test_illegal_examples():
    assert not is_legal(S.BOOTING, S.SPEAKING)
    assert not is_legal(S.LISTENING, S.SPEAKING)           # must go via THINKING
    assert not is_legal(S.THINKING, S.AWAITING_CORRECTION)


def test_any_state_can_go_to_reconnecting():
    for s in S:
        assert is_legal(s, S.RECONNECTING)


def test_assert_transition_raises_on_illegal():
    with pytest.raises(IllegalTransitionError):
        assert_transition(S.LISTENING, S.SPEAKING)


def test_assert_transition_passes_on_legal():
    assert_transition(S.THINKING, S.SPEAKING)              # no raise
