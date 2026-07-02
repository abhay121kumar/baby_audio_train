"""Domain exceptions (LLD v1.2)."""
from __future__ import annotations


class BabyAIError(Exception):
    """Base for all domain errors."""


class IllegalTransitionError(BabyAIError):
    """Raised on an illegal session-state transition (LLD §12)."""


class QueueClosedError(BabyAIError):
    """Raised when operating on a closed queue."""
