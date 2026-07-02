"""ResponseEngine — DecisionDTO → ResponseDTO (LLD §8.5, HLD §5/§13).

Formats only, never decides policy (Rule I22). Rule 64: only the token-repetition act is
EVALUATABLE. Refinements: deterministic template selection (Rule I23 — index 0 by default,
or a seeded RNG), frozen tts_meta schema (Rule I24), verbosity guard (Rule I25).

Pure deps: stdlib random + core (Rule I1). Child-like, warm personality (RGS §7).
"""
from __future__ import annotations

from random import Random

from core.dto import DecisionDTO, ResponseDTO
from core.enums import DecisionType, ResponseType

# Only a token repetition is evaluatable (the baby attempts a token; teacher may correct it).
_EVALUATABLE = frozenset({DecisionType.REPEAT_TOKEN})

# Verbosity limits (Rule I25) — a baby keeps it short.
WORD_LIMIT_NORMAL = 12
WORD_LIMIT_GREET = 20

# Template variants per act ({token} filled when present). REPEAT_TOKEN is emotion-rendered.
_TEMPLATES: dict[DecisionType, tuple[str, ...]] = {
    DecisionType.ASK_REPEAT: ("Again?", "Say again?"),
    DecisionType.PRAISE: ("Yay! I did it!", "I did it!"),
    DecisionType.GREET: ("Hi teacher!", "Hello teacher!"),
    DecisionType.GREET_WITH_MEMORY: (
        "Hi teacher! Yesterday we practiced {token}.",
        "Hi teacher! We practiced {token} before.",
    ),
    DecisionType.ACK_CORRECTION: ("Oh! It's {token}.", "Ah, {token}!"),
    DecisionType.EXPRESS_CONFUSION: ("Hmm... is it {token}?", "Is it {token}?"),
    DecisionType.IDLE: ("...",),
}


class ResponseEngine:
    def __init__(self, rng: Random | None = None, allow_long: bool = False) -> None:
        self._rng = rng                 # injected for deterministic variety (Rule I23)
        self._allow_long = allow_long

    def classify_type(self, decision_type: DecisionType) -> ResponseType:
        return ResponseType.EVALUATABLE if decision_type in _EVALUATABLE else ResponseType.NON_EVALUATABLE

    def generate(self, decision: DecisionDTO) -> ResponseDTO:
        dt = decision.decision_type
        token = decision.target_token
        emotion = decision.emotion
        response_type = self.classify_type(dt)
        expected_token = token if response_type is ResponseType.EVALUATABLE else None

        text = self._render(dt, token, emotion)
        limit = WORD_LIMIT_GREET if dt is DecisionType.GREET_WITH_MEMORY else WORD_LIMIT_NORMAL
        if not self._allow_long and len(text.split()) > limit:
            raise ValueError(f"response exceeds {limit} words (Rule I25): {text!r}")

        meta = {                         # Rule I24 — fixed schema
            "emotion": emotion,
            "interruptible": True,
            "priority": "normal",
            "speech_rate": 0.9 if emotion in ("trying", "unsure") else 1.0,
        }
        return ResponseDTO(text, response_type, expected_token, emotion, meta)

    # ── rendering ────────────────────────────────────────────────────────────
    def _render(self, dt: DecisionType, token: str | None, emotion: str) -> str:
        if dt is DecisionType.REPEAT_TOKEN:          # emotion-rendered, deterministic
            if emotion == "confident":
                return f"{token}!"
            if emotion == "curious":
                return f"{token}?"
            return f"{token}..."
        variants = _TEMPLATES.get(dt, ("...",))
        return variants[self._select(len(variants))].format(token=token)

    def _select(self, n: int) -> int:
        """Deterministic by default (index 0); varied only when a seeded RNG is injected."""
        if self._rng is None or n <= 1:
            return 0
        return self._rng.randrange(n)
