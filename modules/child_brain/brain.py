"""ChildBrain — runtime pedagogical decision engine (LLD §8.4, HLD §6.4).

Policy-only, memory read-only (Rule I18): READS mastery + confusion + its own RAM cognition
and CHOOSES a behavioral act. It must NOT mutate persistence, update learning, or touch the DB
(also enforced structurally by the import-graph test — modules → core/config).

Refinements: confusion hysteresis (Rule I19), epsilon-aware mastery bands (Rule I20),
memory-aware greeting for session continuity (Rule I21).

Pure deps: contracts + domain + config (Rule I1).
"""
from __future__ import annotations

from typing import Any

from config import BrainConfig
from core.contracts import IConfusionRepo, ITokenMasteryRepo
from core.domain.tokens import normalize_token
from core.dto import DecisionDTO, PerceptionDTO
from core.enums import DecisionType

_EPS = 1e-9


def _ge(a: float, b: float) -> bool:
    """Epsilon-aware >= for stable band edges (Rule I20)."""
    return a >= b - _EPS


class ChildBrain:
    def __init__(
        self,
        *,
        token_reader: ITokenMasteryRepo,
        confusion_reader: IConfusionRepo | None = None,
        cfg: BrainConfig | None = None,
    ) -> None:
        self._token_reader = token_reader        # READ-only use (Rule I18)
        self._confusion_reader = confusion_reader
        self._cfg = cfg or BrainConfig()
        # RAM-only cognitive state (HLD §6.4)
        self._current_token: str | None = None
        self._emotion = "warm"
        self._confused = False                   # hysteresis latch (Rule I19)
        self._confused_token: str | None = None

    def decide(self, perception: PerceptionDTO, context: dict) -> DecisionDTO:
        token = normalize_token(perception.token_guess) if perception.token_guess else ""

        if not token:
            return self._greet(context)

        self._current_token = token
        mastery_dto = self._token_reader.get(token)             # read-only
        mastery = mastery_dto.mastery if mastery_dto else 0.0
        neighbors = self._confusion_reader.neighbors(token) if self._confusion_reader else []
        max_confusion = max((w for _, w in neighbors), default=0.0)

        if self._update_confusion(token, max_confusion):
            self._emotion = "unsure"
            return DecisionDTO(DecisionType.EXPRESS_CONFUSION, token, "unsure",
                               f"confused:{max_confusion:.2f}", self._snapshot(mastery, max_confusion))

        self._emotion = self._emotion_for(mastery)
        return DecisionDTO(DecisionType.REPEAT_TOKEN, token, self._emotion,
                           f"practice:{token}", self._snapshot(mastery, max_confusion))

    # ── Rule I21 — greeting uses cognition/memory context if available ────────
    def _greet(self, context: dict) -> DecisionDTO:
        self._emotion = "warm"
        last = context.get("last_practiced_token")
        if last:
            last = normalize_token(last)
            return DecisionDTO(DecisionType.GREET_WITH_MEMORY, last, "warm",
                               f"greet_memory:{last}", self._snapshot())
        return DecisionDTO(DecisionType.GREET, None, "warm", "greet", self._snapshot())

    # ── Rule I19 — confusion hysteresis ──────────────────────────────────────
    def _update_confusion(self, token: str, value: float) -> bool:
        if self._confused and self._confused_token == token:
            confused = value >= self._cfg.confusion_exit_threshold     # stay until below exit
        else:
            confused = value >= self._cfg.confusion_threshold          # enter
        self._confused = confused
        self._confused_token = token if confused else None
        return confused

    # ── Rule I20 — mastery band precedence ───────────────────────────────────
    def _emotion_for(self, mastery: float) -> str:
        if _ge(mastery, self._cfg.mastered_threshold):
            return "confident"
        if _ge(mastery, self._cfg.curious_threshold):
            return "curious"
        return "trying"

    def _snapshot(self, mastery: float | None = None, confusion: float | None = None) -> dict:
        snap: dict[str, Any] = {"current_token": self._current_token, "emotion": self._emotion}
        if mastery is not None:
            snap["mastery"] = mastery
        if confusion is not None:
            snap["max_confusion"] = confusion
        return snap
