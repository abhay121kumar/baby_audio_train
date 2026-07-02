"""All enumerations for Baby AI (LLD v1.2 §5). Standard library only (Rule T9).

Rule I2: the `.value` strings below are the FROZEN wire/DB contract. They are stable,
lowercase, and decoupled from the member names — a member rename must NEVER change a value.
"""
from __future__ import annotations

from enum import IntEnum, StrEnum


class SessionState(StrEnum):
    BOOTING = "booting"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    RECONNECTING = "reconnecting"
    AWAITING_CORRECTION = "awaiting_correction"


class HealthState(StrEnum):              # Rule 60 — orthogonal to SessionState
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    FAILED = "failed"


class FailureReason(StrEnum):
    NONE = "none"
    DEVICE_RECOVERY_FAILED = "device_recovery_failed"
    PERSISTENCE_DEGRADED = "persistence_degraded"
    STT_UNAVAILABLE = "stt_unavailable"
    MEMORY_PRESSURE = "memory_pressure"
    UNKNOWN = "unknown"


class SignalType(StrEnum):               # Rule 58
    NOISE = "noise"
    AMBIGUOUS_SPEECH = "ambiguous_speech"
    VALID_SPEECH = "valid_speech"


class IntentType(StrEnum):
    CORRECTION = "correction"
    NORMAL_INPUT = "normal_input"


class CorrectionStatus(StrEnum):
    VALID = "valid"
    INCOMPLETE = "incomplete"
    CONTRADICTORY = "contradictory"


class ResponseType(StrEnum):             # HLD §13 — drives Rule 64 transition
    EVALUATABLE = "evaluatable"
    NON_EVALUATABLE = "non_evaluatable"


class DecisionType(StrEnum):
    REPEAT_TOKEN = "repeat_token"
    ASK_REPEAT = "ask_repeat"
    PRAISE = "praise"
    GREET = "greet"
    GREET_WITH_MEMORY = "greet_with_memory"
    ACK_CORRECTION = "ack_correction"
    EXPRESS_CONFUSION = "express_confusion"
    IDLE = "idle"


class ErrorSeverity(StrEnum):            # RGS §8 — drives adaptive weight
    MINOR = "minor"
    MODERATE = "moderate"
    SEVERE = "severe"


class EventType(StrEnum):
    MANUAL_INTERRUPT = "manual_interrupt"
    CORRECTION_VALIDATED = "correction_validated"
    TOKEN_MASTERED = "token_mastered"
    DEVICE_FAILURE = "device_failure"
    DEVICE_RECOVERED = "device_recovered"
    UTTERANCE_OBSERVED = "utterance_observed"
    METRICS = "metrics"
    CHECKPOINT = "checkpoint"
    SHUTDOWN = "shutdown"


class EventPriority(IntEnum):
    SOFT = 0
    CRITICAL = 1


class PersistOp(StrEnum):                # Rule 53 — semantic ops, not SQL
    UPDATE_TOKEN_MASTERY = "update_token_mastery"
    UPSERT_ACOUSTIC_TEMPLATE = "upsert_acoustic_template"
    INSERT_CORRECTION_LOG = "insert_correction_log"
    UPDATE_CHILD_STATE = "update_child_state"
    UPSERT_CONFUSION = "upsert_confusion"
    INSERT_SESSION_HISTORY = "insert_session_history"


class FeatureType(StrEnum):              # Rule L3 — extensible; EMBEDDING reserved for Phase 2
    MFCC = "mfcc"


class PlaybackOutcome(StrEnum):
    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    FAILED = "failed"


class PutResult(StrEnum):                # LLD §4 IQueue contract
    ACCEPTED = "accepted"
    DROPPED_OLDEST = "dropped_oldest"
    COALESCED = "coalesced"
    REJECTED = "rejected"


# Event priority classification (LLD §4)
CRITICAL_EVENT_TYPES: frozenset[EventType] = frozenset({
    EventType.MANUAL_INTERRUPT,
    EventType.CORRECTION_VALIDATED,
    EventType.TOKEN_MASTERED,
    EventType.DEVICE_FAILURE,
    EventType.DEVICE_RECOVERED,
    EventType.SHUTDOWN,
})

# Ops that must NEVER be coalesced (HLD §17 — event history)
NON_COALESCIBLE_OPS: frozenset[PersistOp] = frozenset({
    PersistOp.INSERT_CORRECTION_LOG,
    PersistOp.INSERT_SESSION_HISTORY,
})


def priority_of(event_type: EventType) -> EventPriority:
    """Map an event type to its queue priority (LLD §4)."""
    return EventPriority.CRITICAL if event_type in CRITICAL_EVENT_TYPES else EventPriority.SOFT
