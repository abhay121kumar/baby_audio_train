"""PerceptionEngine — speech chunks → structured PerceptionDTO (LLD §8.3, Rule 58).

Orchestrates injected ISTT + (optional) IAcousticMatcher + pure-domain fusion; emits signal_type
so SessionManager stays threshold-free (Rule 58). Engine-agnostic (Rule I1/L6) — testable with fakes.

NOTE: live acoustic-matcher integration was reverted pending an architecture review of the
cross-thread DB ownership bug. The optional `matcher`+`templates` path remains for tests only.
"""
from __future__ import annotations

from typing import Any

from config import ConfidenceConfig
from core.contracts import IAcousticMatcher, ISTT
from core.domain.cues import has_correction_cue, has_lesson_marker
from core.domain.fusion import classify_signal, fuse_confidence
from core.domain.letters import map_to_letter
from core.domain.recognition import recognize
from core.domain.tokens import normalize_token
from core.dto import AcousticTemplateDTO, PerceptionDTO, UtteranceDTO


class PerceptionEngine:
    def __init__(
        self,
        *,
        stt: ISTT,
        clock: Any,
        matcher: IAcousticMatcher | None = None,
        enrolled: dict[str, list[bytes]] | None = None,
        conf_cfg: ConfidenceConfig | None = None,
        short_max_ms: int = 700,
        alphabet_mode: bool = False,
    ) -> None:
        self._stt = stt
        self._matcher = matcher
        self._enrolled = enrolled or {}      # token_id -> [feature blobs]; enables the acoustic producer
        self._clock = clock
        self._conf_cfg = conf_cfg or ConfidenceConfig()
        self._short_max_ms = short_max_ms
        self._alphabet_mode = alphabet_mode

    def process(
        self, utterance: UtteranceDTO, templates: list[AcousticTemplateDTO] | None = None
    ) -> PerceptionDTO:
        stt_res = self._stt.transcribe(utterance)

        match = None
        acoustic_conf = 0.0
        if self._matcher is not None and templates:
            features = self._matcher.extract_features(utterance)
            match = self._matcher.match(features, templates)
            acoustic_conf = match.confidence

        words = stt_res.text.split()
        short = utterance.duration_ms <= self._short_max_ms or len(words) <= 1
        acoustic_available = match is not None
        fusion = fuse_confidence(stt_res.confidence, acoustic_conf, short, self._conf_cfg,
                                 acoustic_available=acoustic_available)
        signal = classify_signal(fusion, self._conf_cfg)

        text_token = normalize_token(words[0]) if len(words) == 1 else ""
        token_guess = (match.token_id if (match and match.token_id) else (text_token or None))
        is_cue = has_correction_cue(stt_res.text)

        ranking: tuple = ()
        if self._alphabet_mode:
            if self._matcher is not None and self._enrolled:
                # ACOUSTIC producer (live Nexa, Rule 8): decide the letter by DTW distance, the SAME
                # shared `recognize()` the standalone live test uses. STT (above) still supplies the
                # correction-cue / lesson-marker flags from the spoken words.
                result = recognize(self._matcher.extract_features(utterance), self._enrolled, self._matcher)
                ranking = result.scores
                if result.accepted or is_cue:
                    token_guess = result.best_token if result.accepted else token_guess
                    fusion = max(fusion, 0.6)
                else:
                    # captured speech the matcher can't place → AMBIGUOUS ("say again"), never NOISE
                    # (the VAD already gated silence, so this is real speech, just unrecognized).
                    fusion = min(max(fusion, self._conf_cfg.noise_max + 0.01),
                                 self._conf_cfg.ambiguous_max - 0.01)
                    token_guess = None
            else:
                # Whisper grammar fallback (no enrolled templates) — unchanged behavior.
                letter = map_to_letter(stt_res.text)
                if letter is not None or is_cue:
                    token_guess = letter if letter is not None else token_guess
                    fusion = max(fusion, 0.6)
                else:
                    fusion = min(fusion, 0.30)
                    token_guess = None
            signal = classify_signal(fusion, self._conf_cfg)

        return PerceptionDTO(
            utterance_id=utterance.utterance_id,
            raw_text=stt_res.text,
            stt_confidence=stt_res.confidence,
            acoustic_match=match,
            fusion_confidence=fusion,
            signal_type=signal,
            token_guess=token_guess,
            is_correction_cue=is_cue,
            captured_at_ms=self._clock.now_ms(),
            is_new_lesson_intent=has_lesson_marker(stt_res.text),
            match_ranking=ranking,
        )
