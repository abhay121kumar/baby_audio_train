"""CorrectionParser — language → structured CorrectionDTO (LLD §8.7, HLD §7.3, Rule 61).

The ONLY place raw correction language is parsed; LearningEngine consumes the DTO, never text.

Token model — an asserted token is a content token NOT preceded by "not"; a negated token IS:
  "no, A"      → assert A                → VALID (correct to A)
  "not A"      → negate A, none asserted → INCOMPLETE (A wrong, no alternative)
  "not A, A"   → A negated AND asserted  → CONTRADICTORY
  "no, A, B"   → two asserted            → CONTRADICTORY (ambiguous)
  "say B"      → lesson marker, no cue   → NORMAL_INPUT (not a correction)
  "A"          → bare asserted, no cue   → VALID (bare-token correction, Rule I10)

Rules: I15 canonical token via normalize_token; I16 negation scope is local (an asserted token
abutting a negated token with no delimiter → INCOMPLETE); I17 severity mapping (MINOR/MODERATE/SEVERE).

Pure logic: stdlib `re` + core + config (Rule I1). Clock injected (Rule T10).
"""
from __future__ import annotations

import re
from typing import Any

from config import CorrectionConfig
from core.domain.tokens import normalize_token
from core.dto import CorrectionDTO, PerceptionDTO
from core.enums import CorrectionStatus, ErrorSeverity, IntentType

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_DELIMS = ",;:"

CUES = frozenset({"no", "not", "wrong", "incorrect", "nope"})
STRONG_CUES = frozenset({"wrong", "incorrect"})
EMPHATIC = frozenset({"absolutely", "definitely", "really", "very"})
LESSON_MARKERS = frozenset({"say", "repeat", "now"})
# Filler removed before token extraction. Single letters are NEVER filler (valid tokens).
FILLER = frozenset({"it", "its", "is", "the", "to", "correct", "please", "s"})
# Emphatic words affect severity (read from `low`) but are NOT content tokens.
_SKIP = CUES | LESSON_MARKERS | FILLER | EMPHATIC


class CorrectionParser:
    def __init__(self, clock: Any, cfg: CorrectionConfig | None = None) -> None:
        self._clock = clock
        self._cfg = cfg or CorrectionConfig()

    def parse(self, perception: PerceptionDTO, context: dict) -> CorrectionDTO:
        raw = perception.raw_text or ""
        toks = [(m.group(), m.group().lower(), m.start(), m.end()) for m in _TOKEN_RE.finditer(raw)]
        low = [t[1] for t in toks]

        has_cue = bool(perception.is_correction_cue) or any(t in CUES for t in low)
        has_lesson = any(t in LESSON_MARKERS for t in low)
        predicted = context.get("predicted_token")
        confidence = perception.fusion_confidence
        source = "text" if context.get("source") == "text" else "voice"
        now = self._clock.now_ms()

        def make(intent, status, token, severity):
            return CorrectionDTO(intent, status, normalize_token(token) if token else None,
                                 predicted, confidence, severity, source, perception.utterance_id, now)

        severity = self._severity(low)

        # New-lesson intent, not a correction (SM routes these to the lesson path — Rule I10).
        if has_lesson and not has_cue:
            return make(IntentType.NORMAL_INPUT, CorrectionStatus.INCOMPLETE, None, ErrorSeverity.MINOR)

        # Classify each token.
        kinds: list[str] = []
        for i, (_o, lo, _s, _e) in enumerate(toks):
            if lo in _SKIP:
                kinds.append("skip")
            elif i > 0 and toks[i - 1][1] == "not":
                kinds.append("negated")
            else:
                kinds.append("asserted")

        negated = {toks[i][1] for i, k in enumerate(kinds) if k == "negated"}

        # Rule I16 — an asserted token abutting a negated token with no delimiter is ambiguous.
        for i, k in enumerate(kinds):
            if k == "asserted" and i > 0 and kinds[i - 1] == "negated":
                gap = raw[toks[i - 1][3]:toks[i][2]]
                if not any(c in gap for c in _DELIMS):
                    return make(IntentType.CORRECTION, CorrectionStatus.INCOMPLETE, None, severity)

        asserted: list[tuple[str, str]] = []
        seen: set[str] = set()
        for i, k in enumerate(kinds):
            if k == "asserted" and toks[i][1] not in seen:
                seen.add(toks[i][1])
                asserted.append((toks[i][0], toks[i][1]))

        if not asserted:
            if has_cue:
                return make(IntentType.CORRECTION, CorrectionStatus.INCOMPLETE, None, severity)
            return make(IntentType.NORMAL_INPUT, CorrectionStatus.INCOMPLETE, None, ErrorSeverity.MINOR)

        if len(asserted) >= 2:
            return make(IntentType.CORRECTION, CorrectionStatus.CONTRADICTORY, None, severity)

        target_orig, target_lo = asserted[0]
        if target_lo in negated:                    # "not A, A"
            return make(IntentType.CORRECTION, CorrectionStatus.CONTRADICTORY, None, severity)
        return make(IntentType.CORRECTION, CorrectionStatus.VALID, target_orig, severity)

    @staticmethod
    def _severity(low: list[str]) -> ErrorSeverity:
        """Rule I17 — MINOR bare token · MODERATE single cue · SEVERE multi-cue/emphatic."""
        cue_count = sum(1 for t in low if t in CUES)
        if cue_count == 0:
            return ErrorSeverity.MINOR
        if cue_count >= 2 or any(t in EMPHATIC for t in low):
            return ErrorSeverity.SEVERE
        return ErrorSeverity.MODERATE
