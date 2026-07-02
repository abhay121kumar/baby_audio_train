"""Acoustic letter recognition — the single shared PRODUCER (Rule 8).

Given a query feature blob + enrolled templates, pick the winner by minimum DTW distance and
decide accept/reject by raw distance (NOT the exp(-gamma*d) confidence — that maps good
distances 12-20 to ~0.16, below the VALID threshold). This is the EXACT decision the standalone
live test made inline; it now lives here so BOTH consumers run identical logic:
  - scripts/recognize_letters.py  (Claude's validation harness)
  - modules/perception (real Nexa / run_baby.ps1, production)

Pure: stdlib only. The matcher is passed in duck-typed (only `.distance(blob_a, blob_b)` is
called) so this stays free of numpy/infrastructure (Rule I1/I3).
"""
from __future__ import annotations

from dataclasses import dataclass

# Tunables — the SINGLE source of truth for both consumers (were inline in recognize_letters.py).
DEFAULT_REJECT_DISTANCE = 25.0   # 24-dim/v3 (C0 dropped) scale: real vowels measured <=22.8, garbage >=27.5
                                 # -> 25 sits in the gap. (Was 35.0 for the 26-dim/v2 feature space.)
DEFAULT_CLOSE_MARGIN = 1.5       # top-1 vs top-2 nearer than this => flag as a close call (unreliable)


@dataclass(frozen=True)
class RecognitionResult:
    best_token: str | None                 # winning token_id (as stored, lowercase); None only if no templates
    best_distance: float                   # DTW distance of the winner
    margin: float                          # second-best distance minus best (inf if <2 tokens)
    scores: tuple[tuple[str, float], ...]  # (token_id, distance) sorted ascending by distance
    accepted: bool                         # best_distance <= reject_distance
    close_call: bool                       # margin < close_margin (winner unreliable)


def recognize(
    query_features: bytes,
    enrolled: dict[str, list[bytes]],
    matcher,
    *,
    reject_distance: float = DEFAULT_REJECT_DISTANCE,
    close_margin: float = DEFAULT_CLOSE_MARGIN,
) -> RecognitionResult:
    """Rank `query_features` against each token's templates (min distance per token), then decide.

    `enrolled`: token_id -> list of stored feature blobs.
    `matcher`:  anything exposing `distance(blob_a, blob_b) -> float`.
    Tie-breaking matches a stable sort over `enrolled` insertion order (same as the test).
    """
    scored: list[tuple[str, float]] = []
    for token_id, blobs in enrolled.items():
        if not blobs:
            continue
        scored.append((token_id, min(matcher.distance(query_features, b) for b in blobs)))
    scored.sort(key=lambda kv: kv[1])

    if not scored:
        return RecognitionResult(None, float("inf"), float("inf"), (), False, False)

    best_token, best = scored[0]
    margin = (scored[1][1] - best) if len(scored) > 1 else float("inf")
    return RecognitionResult(
        best_token=best_token,
        best_distance=best,
        margin=margin,
        scores=tuple(scored),
        accepted=best <= reject_distance,
        close_call=margin < close_margin,
    )
