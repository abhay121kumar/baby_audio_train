"""LearningEngine cold-lane learning (LLD §8.6, Rules 61/I11)."""
from config import LearningConfig
from core.dto import EventDTO, TokenMasteryDTO
from core.enums import EventPriority, EventType, PersistOp, priority_of
from infrastructure.clock import FakeClock
from infrastructure.queues import BoundedQueue, PriorityEventQueue
from modules.learning_engine import LearningEngine


class FakeTokenReader:
    def __init__(self, mastery: dict[str, TokenMasteryDTO] | None = None, raises: bool = False):
        self._m = mastery or {}
        self._raises = raises

    def get(self, token):
        if self._raises:
            raise RuntimeError("db read failed")
        return self._m.get(token)

    def upsert(self, dto):  # unused by reader path
        self._m[dto.token] = dto


class FakeConfusionReader:
    def __init__(self, neighbors=None):
        self._n = neighbors or {}

    def neighbors(self, token):
        return list(self._n.get(token, []))

    def upsert(self, a, b, w, ts):  # unused
        ...


def _correction_event(correct="A", predicted="E", conf=0.9, severity="moderate"):
    return EventDTO(
        event_id="e1", event_type=EventType.CORRECTION_VALIDATED,
        priority=priority_of(EventType.CORRECTION_VALIDATED),
        payload={"correct_token": correct, "predicted_token": predicted,
                 "confidence": conf, "severity": severity},
        created_at_ms=0,
    )


def _build(token_reader=None, confusion_reader=None):
    events = PriorityEventQueue(total_capacity=64, critical_reserved=16)
    persistence: BoundedQueue = BoundedQueue(capacity=256)
    eng = LearningEngine(
        event_queue=events, persistence_queue=persistence,
        token_reader=token_reader or FakeTokenReader(),
        confusion_reader=confusion_reader or FakeConfusionReader(),
        clock=FakeClock(1000), cfg=LearningConfig(),
    )
    return eng, events, persistence


def _drain(q):
    out = []
    while True:
        it = q.get(timeout_ms=0)
        if it is None:
            break
        out.append(it)
    return out


def test_correction_lowers_mastery_and_emits_intents():
    reader = FakeTokenReader({"A": TokenMasteryDTO("A", 0.8, 5, 4, 0.3, 0)})
    eng, events, persistence = _build(token_reader=reader)
    events.try_put(_correction_event(correct="A", predicted="E"))
    assert eng.process_pending() == 1
    intents = _drain(persistence)
    ops = {i.op for i in intents}
    assert PersistOp.UPDATE_TOKEN_MASTERY in ops
    assert PersistOp.UPSERT_CONFUSION in ops
    mastery = next(i for i in intents if i.op is PersistOp.UPDATE_TOKEN_MASTERY)
    assert mastery.payload["mastery"] < 0.8           # correction = failure → mastery drops
    assert mastery.payload["attempts"] == 6
    assert mastery.coalescible and mastery.coalesce_key == "update_token_mastery:A"


def test_no_confusion_intent_without_predicted():
    eng, events, persistence = _build()
    events.try_put(_correction_event(correct="A", predicted=None))
    eng.process_pending()
    ops = {i.op for i in _drain(persistence)}
    assert ops == {PersistOp.UPDATE_TOKEN_MASTERY}


def test_unknown_token_starts_from_zero():
    eng, events, persistence = _build()           # empty reader
    events.try_put(_correction_event(correct="Z", predicted=None))
    eng.process_pending()
    intent = _drain(persistence)[0]
    assert intent.payload["attempts"] == 1
    assert 0.0 <= intent.payload["mastery"] <= 1.0


def test_confusion_increment_accumulates_from_existing_weight():
    conf = FakeConfusionReader({"E": [("A", 0.2)]})
    eng, events, persistence = _build(confusion_reader=conf)
    events.try_put(_correction_event(correct="A", predicted="E"))
    eng.process_pending()
    c = next(i for i in _drain(persistence) if i.op is PersistOp.UPSERT_CONFUSION)
    assert c.payload["weight"] == 0.2 + LearningConfig().confusion_increment


def test_non_correction_events_ignored():
    eng, events, persistence = _build()
    events.try_put(EventDTO("m", EventType.METRICS, EventPriority.SOFT, {}, 0))
    eng.process_pending()
    assert _drain(persistence) == []


def test_atomic_no_partial_emit_on_compute_error():
    # Rule I11 — reader raises mid-compute → NOTHING emitted
    eng, events, persistence = _build(token_reader=FakeTokenReader(raises=True))
    events.try_put(_correction_event())
    eng.process_pending()
    assert _drain(persistence) == []
    assert eng.failed_events == 1


def test_decay_intent_lowers_mastery_over_time():
    eng, _, _ = _build()
    dto = TokenMasteryDTO("A", 0.9, 3, 2, 0.3, last_seen_ms=0)
    intent = eng.decay_intent(dto, now_ms=10_000_000, neighbors=[("E", 0.3)])
    assert intent.op is PersistOp.UPDATE_TOKEN_MASTERY
    assert intent.payload["mastery"] < 0.9


def test_confusion_is_directional_not_mirrored():
    # Rule I12 — predicted=E, correct=A → emit ONLY (E, A), never (A, E)
    eng, events, persistence = _build()
    events.try_put(_correction_event(correct="A", predicted="E"))
    eng.process_pending()
    conf = [i for i in _drain(persistence) if i.op is PersistOp.UPSERT_CONFUSION]
    assert len(conf) == 1
    assert conf[0].payload["token_a"] == "E" and conf[0].payload["token_b"] == "A"


def test_duplicate_events_ignored():
    # Rule I13 — same event_id processed once, replays ignored
    reader = FakeTokenReader({"A": TokenMasteryDTO("A", 0.8, 1, 0, 0.3, 0)})
    eng, events, persistence = _build(token_reader=reader)
    for _ in range(3):
        events.try_put(_correction_event(correct="A", predicted="E"))   # same event_id "e1"
    eng.process_pending()
    masteries = [i for i in _drain(persistence) if i.op is PersistOp.UPDATE_TOKEN_MASTERY]
    assert len(masteries) == 1                  # no replay amplification
    assert eng.metrics().duplicate_events == 2


def test_metrics_observable():
    # Rule I14
    eng, events, persistence = _build()
    events.try_put(_correction_event(correct="A", predicted=None))
    eng.process_pending()
    m = eng.metrics()
    assert (m.processed_events, m.failed_events, m.duplicate_events) == (1, 0, 0)


def test_failed_event_not_remembered_allows_later_retry():
    # compute fails (reader raises) → failed++, NOT remembered; a fixed retry can still apply
    reader = FakeTokenReader(raises=True)
    eng, events, persistence = _build(token_reader=reader)
    events.try_put(_correction_event())
    eng.process_pending()
    assert eng.metrics().failed_events == 1
    reader._raises = False                      # "DB" recovers
    events.try_put(_correction_event())         # same event_id retried
    eng.process_pending()
    assert eng.metrics().processed_events == 1  # applied on retry (not dropped as duplicate)
