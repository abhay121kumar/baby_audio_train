"""Autonomous Loop v0: pure decision logic (3-state confidence + spoken responses). No audio/threads."""
import pathlib
import sys

SCRIPTS = pathlib.Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from autonomous_loop import correction_ack, decide_state, response_text  # noqa: E402
from core.domain.recognition import RecognitionResult  # noqa: E402


def _res(best, accepted, dist, margin, close):
    return RecognitionResult(best_token=best, best_distance=dist, margin=margin,
                             scores=((best, dist),), accepted=accepted, close_call=close)


def test_state_reject_when_none_or_not_accepted():
    assert decide_state(None) == "REJECT"
    assert decide_state(_res("a", False, 27.0, 5.0, False)) == "REJECT"   # dist > reject


def test_state_uncertain_on_close_call_or_near_reject():
    assert decide_state(_res("a", True, 13.0, 1.0, True)) == "UNCERTAIN"    # close_call
    assert decide_state(_res("a", True, 23.0, 5.0, False)) == "UNCERTAIN"   # dist >= near_reject (22)


def test_state_confident_when_clear():
    assert decide_state(_res("a", True, 13.0, 6.0, False)) == "CONFIDENT"


def test_response_text_per_state():
    assert response_text("CONFIDENT", "A") == "A."
    assert response_text("UNCERTAIN", "A").startswith("I think that was A")   # tentative; no typed-answer prompt
    assert "didn't catch" in response_text("REJECT", "?")


def test_correction_ack_uppercases_truth():
    assert correction_ack("e") == "Got it. You said E."
