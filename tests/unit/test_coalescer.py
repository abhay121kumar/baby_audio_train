"""Persistence coalescing (HLD §17, LLD §10.5)."""
from core.dto import PersistenceIntentDTO
from core.enums import PersistOp
from storage.dbwriter import coalesce


def _intent(op: PersistOp, key, coalescible: bool, i: int) -> PersistenceIntentDTO:
    return PersistenceIntentDTO(
        version=1, op=op, payload={"i": i}, intent_id=str(i),
        coalescible=coalescible, created_at_ms=i, coalesce_key=key,
    )


def test_coalesce_keeps_last_state_write_per_key():
    out = coalesce([
        _intent(PersistOp.UPDATE_TOKEN_MASTERY, "A", True, 1),
        _intent(PersistOp.UPDATE_TOKEN_MASTERY, "A", True, 2),
    ])
    assert len(out) == 1 and out[0].payload["i"] == 2


def test_coalesce_never_drops_event_history():
    out = coalesce([
        _intent(PersistOp.INSERT_CORRECTION_LOG, None, False, 1),
        _intent(PersistOp.INSERT_CORRECTION_LOG, None, False, 2),
    ])
    assert [x.payload["i"] for x in out] == [1, 2]


def test_coalesce_mixed_keys_preserves_order():
    out = coalesce([
        _intent(PersistOp.UPDATE_TOKEN_MASTERY, "A", True, 1),
        _intent(PersistOp.UPDATE_TOKEN_MASTERY, "B", True, 2),
        _intent(PersistOp.UPDATE_TOKEN_MASTERY, "A", True, 3),
    ])
    # A superseded to last (3); B kept; order preserved
    assert [x.payload["i"] for x in out] == [2, 3]
