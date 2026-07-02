"""CorrectionParser language → CorrectionDTO (LLD §8.7, Rules 61, I10, I15, I16, I17)."""
from core.dto import PerceptionDTO
from core.enums import CorrectionStatus, ErrorSeverity, IntentType, SignalType
from infrastructure.clock import FakeClock
from modules.correction_parser import CorrectionParser


def _p(text, cue=False, uid="u1") -> PerceptionDTO:
    return PerceptionDTO(uid, text, 0.8, None, 0.8, SignalType.VALID_SPEECH, None, cue, 0)


def _parser():
    return CorrectionParser(FakeClock(123))


# ── valid extractions (tokens normalized lowercase — Rule I15) ───────────────
def test_explicit_correction_to_token():
    c = _parser().parse(_p("No, A", cue=True), {"predicted_token": "e"})
    assert c.intent is IntentType.CORRECTION
    assert c.status is CorrectionStatus.VALID
    assert c.correct_token == "a"
    assert c.predicted_token == "e"
    assert c.severity is ErrorSeverity.MODERATE


def test_extracts_after_filler_and_normalizes():
    c = _parser().parse(_p("wrong, it's B", cue=True), {})
    assert c.status is CorrectionStatus.VALID
    assert c.correct_token == "b"
    assert c.severity is ErrorSeverity.MODERATE          # single cue (I17)


def test_bare_token_is_valid_correction_minor():
    c = _parser().parse(_p("A"), {"predicted_token": "e"})
    assert c.status is CorrectionStatus.VALID
    assert c.correct_token == "a"
    assert c.severity is ErrorSeverity.MINOR


def test_punctuation_and_spacing_normalized():
    c = _parser().parse(_p(" A. "), {})
    assert c.correct_token == "a"


def test_negate_then_different_token_is_valid():
    c = _parser().parse(_p("not A, B", cue=True), {})
    assert c.status is CorrectionStatus.VALID
    assert c.correct_token == "b"


# ── non-corrections / incomplete ─────────────────────────────────────────────
def test_lesson_marker_is_normal_input():
    c = _parser().parse(_p("now say B"), {})
    assert c.intent is IntentType.NORMAL_INPUT
    assert c.correct_token is None


def test_cue_without_token_is_incomplete():
    c = _parser().parse(_p("no", cue=True), {})
    assert c.status is CorrectionStatus.INCOMPLETE
    assert c.correct_token is None


def test_negated_only_is_incomplete():
    c = _parser().parse(_p("not A", cue=True), {})
    assert c.status is CorrectionStatus.INCOMPLETE
    assert c.correct_token is None


# ── Rule I16 — local negation scope ──────────────────────────────────────────
def test_negation_scope_no_delimiter_is_incomplete():
    # "not A B" — no delimiter between A and B → ambiguous scope → INCOMPLETE
    c = _parser().parse(_p("not A B", cue=True), {})
    assert c.status is CorrectionStatus.INCOMPLETE
    assert c.correct_token is None


# ── contradictions ───────────────────────────────────────────────────────────
def test_negate_and_assert_same_token_is_contradictory():
    c = _parser().parse(_p("not A, A", cue=True), {})
    assert c.status is CorrectionStatus.CONTRADICTORY
    assert c.correct_token is None


def test_two_distinct_targets_is_contradictory():
    c = _parser().parse(_p("no, A, B", cue=True), {})
    assert c.status is CorrectionStatus.CONTRADICTORY
    assert c.correct_token is None


# ── Rule I17 — severity ──────────────────────────────────────────────────────
def test_multi_cue_is_severe():
    c = _parser().parse(_p("no, wrong, it's B", cue=True), {})
    assert c.status is CorrectionStatus.VALID
    assert c.correct_token == "b"
    assert c.severity is ErrorSeverity.SEVERE


def test_emphatic_is_severe():
    c = _parser().parse(_p("absolutely not A, B", cue=True), {})
    assert c.status is CorrectionStatus.VALID
    assert c.correct_token == "b"
    assert c.severity is ErrorSeverity.SEVERE


def test_source_from_context():
    c = _parser().parse(_p("A"), {"source": "text"})
    assert c.source == "text"
