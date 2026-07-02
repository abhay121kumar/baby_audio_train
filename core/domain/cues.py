"""Shared cue/lesson keyword detection (used by PerceptionEngine; CorrectionParser has its own
richer copy). Pure stdlib + core."""
from __future__ import annotations

import re

_TOK = re.compile(r"[a-z0-9]+")

CORRECTION_CUES = frozenset({"no", "not", "wrong", "incorrect", "nope"})
LESSON_MARKERS = frozenset({"say", "repeat", "now"})


def tokens(text: str) -> list[str]:
    return _TOK.findall((text or "").lower())


def has_correction_cue(text: str) -> bool:
    return any(t in CORRECTION_CUES for t in tokens(text))


def has_lesson_marker(text: str) -> bool:
    return any(t in LESSON_MARKERS for t in tokens(text))
