"""ResponseEngine formatting (LLD §8.5, Rule 64, I22)."""
from core.dto import DecisionDTO
from core.enums import DecisionType, ResponseType
from modules.response_engine import ResponseEngine

RE = ResponseEngine()


def _d(dt, token=None, emotion="happy") -> DecisionDTO:
    return DecisionDTO(dt, token, emotion, "reason", {})


def test_repeat_is_evaluatable_with_expected_token():
    r = RE.generate(_d(DecisionType.REPEAT_TOKEN, "a", "confident"))
    assert r.response_type is ResponseType.EVALUATABLE
    assert r.expected_token == "a"
    assert "a" in r.text.lower()


def test_only_repeat_token_is_evaluatable():
    for dt in DecisionType:
        rt = RE.classify_type(dt)
        if dt is DecisionType.REPEAT_TOKEN:
            assert rt is ResponseType.EVALUATABLE
        else:
            assert rt is ResponseType.NON_EVALUATABLE


def test_non_evaluatable_has_no_expected_token():
    r = RE.generate(_d(DecisionType.ASK_REPEAT))
    assert r.response_type is ResponseType.NON_EVALUATABLE
    assert r.expected_token is None
    assert r.text == "Again?"


def test_greet_text():
    r = RE.generate(_d(DecisionType.GREET))
    assert r.text == "Hi teacher!"
    assert r.response_type is ResponseType.NON_EVALUATABLE


def test_greet_with_memory_mentions_token():
    r = RE.generate(_d(DecisionType.GREET_WITH_MEMORY, "a"))
    assert "a" in r.text.lower()
    assert r.response_type is ResponseType.NON_EVALUATABLE


def test_ack_correction_mentions_token():
    r = RE.generate(_d(DecisionType.ACK_CORRECTION, "b"))
    assert "b" in r.text.lower()


def test_express_confusion_is_non_evaluatable_and_mentions_token():
    r = RE.generate(_d(DecisionType.EXPRESS_CONFUSION, "a"))
    assert r.response_type is ResponseType.NON_EVALUATABLE
    assert "a" in r.text.lower()


def test_repeat_phrasing_renders_emotion():
    assert RE.generate(_d(DecisionType.REPEAT_TOKEN, "a", "confident")).text == "a!"
    assert RE.generate(_d(DecisionType.REPEAT_TOKEN, "a", "curious")).text == "a?"
    assert RE.generate(_d(DecisionType.REPEAT_TOKEN, "a", "trying")).text == "a..."


def test_tts_meta_schema_fixed():
    # Rule I24 — exact schema
    r = RE.generate(_d(DecisionType.REPEAT_TOKEN, "a", "confident"))
    assert set(r.tts_meta) == {"emotion", "interruptible", "priority", "speech_rate"}
    assert r.tts_meta["emotion"] == "confident"
    assert r.tts_meta["interruptible"] is True
    assert r.tts_meta["priority"] == "normal"
    assert r.tts_meta["speech_rate"] == 1.0


def test_speech_rate_slows_for_unsure():
    r = RE.generate(_d(DecisionType.EXPRESS_CONFUSION, "a", "unsure"))
    assert r.tts_meta["speech_rate"] == 0.9


def test_all_acts_within_verbosity_limit():
    # Rule I25 — even with a longer token, no act exceeds its limit
    from modules.response_engine.engine import WORD_LIMIT_GREET, WORD_LIMIT_NORMAL
    for dt in DecisionType:
        r = RE.generate(_d(dt, "apple", "curious"))
        limit = WORD_LIMIT_GREET if dt is DecisionType.GREET_WITH_MEMORY else WORD_LIMIT_NORMAL
        assert len(r.text.split()) <= limit


def test_template_selection_deterministic_under_seed():
    # Rule I23 — same seed → same sequence; default (no rng) → stable index 0
    from random import Random
    a = ResponseEngine(rng=Random(0))
    b = ResponseEngine(rng=Random(0))
    seq_a = [a.generate(_d(DecisionType.GREET)).text for _ in range(5)]
    seq_b = [b.generate(_d(DecisionType.GREET)).text for _ in range(5)]
    assert seq_a == seq_b
    default = ResponseEngine()
    assert default.generate(_d(DecisionType.GREET)).text == "Hi teacher!"  # index 0


def test_meta_has_emotion_and_interruptible():
    r = RE.generate(_d(DecisionType.REPEAT_TOKEN, "a", "confident"))
    assert r.tts_meta["emotion"] == "confident"
    assert r.tts_meta["interruptible"] is True
