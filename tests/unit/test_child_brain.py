"""ChildBrain pedagogical policy (LLD §8.4, Rule I18)."""
from core.dto import PerceptionDTO, TokenMasteryDTO
from core.enums import DecisionType, SignalType
from modules.child_brain import ChildBrain


class FakeTokenReader:
    def __init__(self, mastery=None):
        self._m = mastery or {}

    def get(self, token):
        return self._m.get(token)

    def upsert(self, dto):  # present but ChildBrain must never call it (Rule I18)
        raise AssertionError("ChildBrain must not write (Rule I18)")


class FakeConfusionReader:
    def __init__(self, neighbors=None):
        self._n = neighbors or {}

    def neighbors(self, token):
        return list(self._n.get(token, []))

    def upsert(self, *a):
        raise AssertionError("ChildBrain must not write (Rule I18)")


def _p(token, signal=SignalType.VALID_SPEECH) -> PerceptionDTO:
    return PerceptionDTO("u1", token or "", 0.8, None, 0.8, signal, token, False, 0)


class MutableConfusionReader:
    def __init__(self, token, weight=0.0):
        self.token, self.weight = token, weight

    def neighbors(self, token):
        return [("e", self.weight)] if token == self.token else []

    def upsert(self, *a):
        raise AssertionError("ChildBrain must not write (Rule I18)")


def test_no_token_greets():
    brain = ChildBrain(token_reader=FakeTokenReader())
    d = brain.decide(_p(None), {})
    assert d.decision_type is DecisionType.GREET
    assert d.target_token is None


def test_greet_with_memory_when_context_has_last_token():
    # Rule I21 — session continuity
    brain = ChildBrain(token_reader=FakeTokenReader())
    d = brain.decide(_p(None), {"last_practiced_token": "A"})
    assert d.decision_type is DecisionType.GREET_WITH_MEMORY
    assert d.target_token == "a"


def test_mastery_band_edges_epsilon_aware():
    # Rule I20 — exact inclusivity
    brain = ChildBrain(token_reader=FakeTokenReader({
        "a": TokenMasteryDTO("a", 0.85, 1, 1, 0.3, 0),
        "b": TokenMasteryDTO("b", 0.8499, 1, 0, 0.3, 0),
        "c": TokenMasteryDTO("c", 0.40, 1, 0, 0.3, 0),
        "d": TokenMasteryDTO("d", 0.3999, 1, 0, 0.3, 0),
    }))
    assert brain.decide(_p("a"), {}).emotion == "confident"   # exactly 0.85
    assert brain.decide(_p("b"), {}).emotion == "curious"     # just below
    assert brain.decide(_p("c"), {}).emotion == "curious"     # exactly 0.40
    assert brain.decide(_p("d"), {}).emotion == "trying"      # just below


def test_confusion_hysteresis_no_thrash():
    # Rule I19 — enter ≥0.50, exit <0.40; in between → stay in current mode
    reader = FakeTokenReader({"a": TokenMasteryDTO("a", 0.6, 5, 3, 0.3, 0)})
    conf = MutableConfusionReader("a", 0.0)
    brain = ChildBrain(token_reader=reader, confusion_reader=conf)

    conf.weight = 0.51
    assert brain.decide(_p("a"), {}).decision_type is DecisionType.EXPRESS_CONFUSION   # enter
    conf.weight = 0.45
    assert brain.decide(_p("a"), {}).decision_type is DecisionType.EXPRESS_CONFUSION   # stay (≥exit)
    conf.weight = 0.39
    assert brain.decide(_p("a"), {}).decision_type is DecisionType.REPEAT_TOKEN        # leave (<exit)
    conf.weight = 0.45
    assert brain.decide(_p("a"), {}).decision_type is DecisionType.REPEAT_TOKEN        # no re-enter (<enter)
    conf.weight = 0.55
    assert brain.decide(_p("a"), {}).decision_type is DecisionType.EXPRESS_CONFUSION   # re-enter


def test_known_high_mastery_repeats_confident():
    reader = FakeTokenReader({"a": TokenMasteryDTO("a", 0.9, 10, 9, 0.3, 0)})
    brain = ChildBrain(token_reader=reader)
    d = brain.decide(_p("A"), {})                 # normalized → "a"
    assert d.decision_type is DecisionType.REPEAT_TOKEN
    assert d.target_token == "a"
    assert d.emotion == "confident"


def test_low_mastery_repeats_trying():
    reader = FakeTokenReader({"a": TokenMasteryDTO("a", 0.1, 2, 0, 0.3, 0)})
    brain = ChildBrain(token_reader=reader)
    d = brain.decide(_p("a"), {})
    assert d.decision_type is DecisionType.REPEAT_TOKEN
    assert d.emotion == "trying"


def test_unknown_token_repeats_trying_from_zero():
    brain = ChildBrain(token_reader=FakeTokenReader())
    d = brain.decide(_p("z"), {})
    assert d.decision_type is DecisionType.REPEAT_TOKEN
    assert d.context_snapshot["mastery"] == 0.0


def test_high_confusion_expresses_confusion():
    reader = FakeTokenReader({"a": TokenMasteryDTO("a", 0.6, 5, 3, 0.3, 0)})
    conf = FakeConfusionReader({"a": [("e", 0.7)]})
    brain = ChildBrain(token_reader=reader, confusion_reader=conf)
    d = brain.decide(_p("a"), {})
    assert d.decision_type is DecisionType.EXPRESS_CONFUSION
    assert d.emotion == "unsure"


def test_brain_never_writes(monkeypatch):
    # Rule I18 — readers raise on write; a full decide path must not trigger them
    reader = FakeTokenReader({"a": TokenMasteryDTO("a", 0.5, 1, 0, 0.3, 0)})
    conf = FakeConfusionReader({"a": [("e", 0.1)]})
    brain = ChildBrain(token_reader=reader, confusion_reader=conf)
    brain.decide(_p("a"), {})        # no AssertionError → no write attempted
