"""All DTOs for Baby AI (LLD v1.2 §6).

Frozen/immutable — modules communicate only via DTOs; no cross-module state
mutation, no shared mutable memory (HLD §8). Standard library only (Rule T9).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from core.enums import (
    CorrectionStatus,
    DecisionType,
    ErrorSeverity,
    EventPriority,
    EventType,
    FailureReason,
    FeatureType,
    HealthState,
    IntentType,
    PersistOp,
    PlaybackOutcome,
    ResponseType,
    SignalType,
)


# ── Audio ────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class AudioFrameDTO:
    seq: int
    pcm: bytes                       # PCM16 mono; numpy stays in infrastructure (Rule I1)
    sample_rate: int
    captured_at_ms: int              # from IClock (Rule T10)
    energy: float
    vad_is_speech: bool              # light VAD (HLD §10)


@dataclass(frozen=True)
class UtteranceDTO:
    utterance_id: str
    pcm: bytes
    sample_rate: int
    start_ms: int
    end_ms: int
    duration_ms: int


@dataclass(frozen=True)
class PlaybackResult:
    outcome: PlaybackOutcome
    played_ms: int


# ── Perception ───────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class MatchResultDTO:                 # IAcousticMatcher output (Rule L4)
    token_id: str | None
    distance: float
    confidence: float
    matched_template_id: str | None
    feature_type: FeatureType
    feature_version: int             # Rule L3


@dataclass(frozen=True)
class STTResultDTO:
    text: str
    confidence: float
    started_ms: int
    latency_ms: int


@dataclass(frozen=True)
class PerceptionDTO:                  # Rule 58 — carries signal_type
    utterance_id: str
    raw_text: str
    stt_confidence: float
    acoustic_match: MatchResultDTO | None
    fusion_confidence: float
    signal_type: SignalType
    token_guess: str | None
    is_correction_cue: bool          # explicit correction marker (Layer-1 cue, HLD §14)
    captured_at_ms: int
    is_new_lesson_intent: bool = False  # "say B" / "now repeat C" — routing precedence (Rule I10)
    match_ranking: tuple = ()           # (token_id, distance) sorted, from the acoustic producer — for the log only
    # NOTE: deliberately NOT versioned — never crosses a thread (Perception on T1)
    # nor persists, so a wire version would be dead weight (Issue 8 resolution).


@dataclass(frozen=True)
class CorrectionDTO:                  # CorrectionParser → LearningEngine (Rule 61)
    intent: IntentType
    status: CorrectionStatus
    correct_token: str | None
    predicted_token: str | None
    confidence: float
    severity: ErrorSeverity
    source: str                      # "voice" | "text"
    utterance_ref: str
    created_at_ms: int


# ── Cognition ────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class DecisionDTO:
    decision_type: DecisionType
    target_token: str | None
    emotion: str
    reason: str
    context_snapshot: dict = field(default_factory=dict)   # copy, not a live ref (HLD §8)


@dataclass(frozen=True)
class ResponseDTO:                    # HLD §5/§13
    text: str
    response_type: ResponseType
    expected_token: str | None
    emotion: str
    tts_meta: dict = field(default_factory=dict)


# ── System / queues ──────────────────────────────────────────────────────────
@dataclass(frozen=True)
class EventDTO:                       # Event Queue payload
    event_id: str
    event_type: EventType
    priority: EventPriority
    payload: dict
    created_at_ms: int
    version: int = 1                 # wire schema version (Issue 8 — crosses async boundary)
    coalesce_key: str | None = None  # duplicate-CRITICAL coalescing (Rule L8)


@dataclass(frozen=True)
class PersistenceIntentDTO:           # Rule 53 — semantic intent, not SQL
    version: int
    op: PersistOp
    payload: dict
    intent_id: str
    coalescible: bool
    created_at_ms: int
    coalesce_key: str | None = None


# ── Memory ───────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class AcousticTemplateDTO:            # Rule L3 + RGS §17
    template_id: str
    token_id: str
    feature_type: FeatureType
    feature_version: int
    vector_blob: bytes               # distilled features — NEVER raw audio (Rule 30)
    quality_score: float
    role: str                        # normal|fast|emphasized|soft|recent_best
    created_at_ms: int


@dataclass(frozen=True)
class TokenMasteryDTO:
    token: str
    mastery: float
    attempts: int
    successes: int
    alpha: float
    last_seen_ms: int


# ── Health / interrupt ───────────────────────────────────────────────────────
@dataclass(frozen=True)
class HealthStatusDTO:
    health_state: HealthState
    failure_reason: FailureReason
    since_ms: int


@dataclass(frozen=True)
class InterruptSignalDTO:
    source: str                      # "ESC"
    requested_at_ms: int


@dataclass(frozen=True)
class LearningMetricsDTO:            # Rule I14 — observable cold-lane health
    processed_events: int
    failed_events: int
    duplicate_events: int


@dataclass(frozen=True)
class AudioSupervisorMetricsDTO:     # Rule I28 — observable device health
    reconnecting: bool
    retry_attempt: int
    critical_pending: bool
    last_failure_reason: str | None
