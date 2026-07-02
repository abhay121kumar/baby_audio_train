"""Session-state transition table (LLD §12, RGS §25, HLD §11).

Health states are NOT modeled here — they are orthogonal (Rule 60), which keeps
this table from exploding. Any state may transition to RECONNECTING on device failure.
"""
from __future__ import annotations

from core.enums import SessionState as S
from core.errors import IllegalTransitionError

# Legal transitions. Everything not listed is illegal.
LEGAL_TRANSITIONS: dict[S, frozenset[S]] = {
    S.BOOTING: frozenset({S.LISTENING, S.RECONNECTING}),
    S.LISTENING: frozenset({S.THINKING, S.LISTENING, S.RECONNECTING}),
    S.THINKING: frozenset({S.SPEAKING, S.LISTENING, S.RECONNECTING}),
    S.SPEAKING: frozenset({S.AWAITING_CORRECTION, S.LISTENING, S.RECONNECTING}),
    # Rule L9 — exit is event-driven; normal input is evaluated lazily → THINKING
    S.AWAITING_CORRECTION: frozenset({S.THINKING, S.LISTENING, S.RECONNECTING}),
    S.RECONNECTING: frozenset({S.LISTENING, S.RECONNECTING}),
}


def is_legal(frm: S, to: S) -> bool:
    return to in LEGAL_TRANSITIONS.get(frm, frozenset())


def assert_transition(frm: S, to: S) -> None:
    if not is_legal(frm, to):
        raise IllegalTransitionError(f"illegal session transition: {frm} -> {to}")
