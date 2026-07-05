"""Lock rule for the training harness (scripts/train_letters.evaluate_lock).

Pure logic: a letter locks when >= MIN_PASS of its 7 styles were recognized correctly.
"""
import pathlib
import sys

SCRIPTS = pathlib.Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from core.domain.recognition import RecognitionResult  # noqa: E402
from train_letters import (  # noqa: E402
    FAINT_PEAK_WATCH,
    MIN_PASS,
    STYLES,
    _dump_query_mfcc,
    benchmark_metrics,
    benchmark_trial,
    evaluate_lock,
    verify_style,
    wrong_trial_diagnosis,
)


class _ByteMatcher:
    def distance(self, q, b):
        return float(abs(q[0] - b[0]))


def test_wrong_diagnosis_matcher_case():
    # query=50; prompted I closer ON AVERAGE (mean 11) but a single U:high outlier (dist 1) won via min
    roles = {"i": [("normal", bytes([60])), ("low", bytes([62]))],
             "u": [("high", bytes([51])), ("loud", bytes([90]))]}
    d = wrong_trial_diagnosis(bytes([50]), roles, _ByteMatcher(), prompted="i", heard="U")
    assert d["prompted_mean"] == 11.0 and d["heard_mean"] == 20.5
    assert d["verdict"].startswith("MATCHER")          # I closer on avg -> a U outlier stole it


def test_wrong_diagnosis_front_end_case():
    # query=50; the HEARD class U is closer on average -> features genuinely landed in U space
    roles = {"i": [("normal", bytes([90])), ("low", bytes([92]))],
             "u": [("high", bytes([48])), ("loud", bytes([52]))]}
    d = wrong_trial_diagnosis(bytes([50]), roles, _ByteMatcher(), prompted="i", heard="U")
    assert d["heard_mean"] < d["prompted_mean"]
    assert d["verdict"].startswith("FRONT-END")


def _res(best, accepted, scores):
    return RecognitionResult(
        best_token=best, best_distance=scores[0][1],
        margin=(scores[1][1] - scores[0][1]) if len(scores) > 1 else float("inf"),
        scores=tuple(scores), accepted=accepted, close_call=False)


def _verify(captures, results, store):
    caps = iter(captures)
    res = iter(results)
    return verify_style(
        "a", "quiet",
        capture=lambda l, s: next(caps),
        feats=lambda seg, dur: seg.encode(),       # 'A' -> b'A'
        load_all=lambda: {"x": [b"_"]},
        matcher=None,
        store=lambda l, s, blob, q: store.append((l, s, blob)),
        recognize_fn=lambda blob, enr, m: next(res),
        emit=lambda *a: None)


# ── S1: store ONLY the validated sample, NEVER a failed one ───────────────────
def test_verify_style_first_try_stores_the_sample():
    store = []
    ok = _verify([("A", 0.5, 0.4)], [_res("a", True, [("a", 8.0), ("o", 14.0)])], store)
    assert ok is True and store == [("a", "quiet", b"A")]


def test_verify_style_stores_only_the_validated_sample_not_the_failed_one():
    store = []
    ok = _verify(
        [("A", 0.5, 0.4), ("B", 0.5, 0.4)],                       # 1st fails, 2nd passes
        [_res("o", True, [("o", 10.0), ("a", 12.0)]),            # WRONG -> must NOT store b'A'
         _res("a", True, [("a", 9.0), ("o", 15.0)])],            # OK    -> store the validated b'B'
        store)
    assert ok is True
    assert store == [("a", "quiet", b"B")]                        # the failed b'A' was never persisted


def test_verify_style_full_failure_stores_nothing():
    store = []
    wrong = _res("o", True, [("o", 10.0), ("a", 12.0)])
    ok = _verify([("A", 0.5, 0.4)] * 5, [wrong] * 5, store)
    assert ok is False and store == []                           # nothing persisted on a hard fail


def test_verify_style_benchmark_format_slip_reprompts_not_counted():
    # Rule 15: verify now uses the benchmark interaction — blind typed-ask FIRST; a slip (typed !=
    # prompted) re-prompts WITHOUT counting as a try and WITHOUT storing.
    store = []
    caps = iter([("X", 0.5, 0.4), ("Y", 0.5, 0.4)])              # 1st capture = slip, 2nd = confirmed OK
    typed = iter(["o", "a"])                                      # slip 'o' (prompt is a), then 'a'
    res = iter([_res("a", True, [("a", 8.0), ("o", 14.0)]),      # result of the slipped capture (discarded)
                _res("a", True, [("a", 9.0), ("o", 15.0)])])
    lines = []
    ok = verify_style(
        "a", "quiet",
        capture=lambda l, s: next(caps),
        feats=lambda seg, dur: seg.encode(),
        load_all=lambda: {"x": [b"_"]},
        matcher=None,
        store=lambda l, s, blob, q: store.append((l, s, blob)),
        recognize_fn=lambda blob, enr, m: next(res),
        ask_typed=lambda p: next(typed),
        emit=lines.append)
    assert ok is True
    assert store == [("a", "quiet", b"Y")]                       # only the CONFIRMED capture stored
    assert any("slip" in ln for ln in lines)                     # the slip was announced, not counted


# ── S2: benchmark mode (pure metrics + trial logic) ──────────────────────────
def test_benchmark_metrics_accuracy_and_confusion():
    trials = [
        {"prompt": "A", "heard": "A", "correct": True, "margin": 5.0},
        {"prompt": "E", "heard": "A", "correct": False, "margin": 1.0},   # E heard as A
        {"prompt": "O", "heard": "O", "correct": True, "margin": 8.0},
    ]
    m = benchmark_metrics(trials)
    assert m["n"] == 3 and m["correct"] == 2 and m["accuracy"] == round(2 / 3, 3)
    assert m["confusion"]["E"] == {"A": 1}            # confusion matrix reveals E->A
    assert m["confusion"]["A"] == {"A": 1}
    assert m["margins"]["median"] == 5.0
    assert m["fragile"] == {"margin_lt1": 0, "margin_lt2": 0, "distance_gt25": 0}
    assert m["exposure"] == {}                        # trials carry no winner_role -> no exposure


def test_benchmark_metrics_template_exposure_false_rate():
    # I:loud wins 2 correct + 1 wrong (an A heard as I via I:loud) -> false-rate = 1/3
    trials = [
        {"prompt": "I", "heard": "I", "correct": True,  "margin": 8, "distance": 12, "winner_role": "loud"},
        {"prompt": "I", "heard": "I", "correct": True,  "margin": 7, "distance": 13, "winner_role": "loud"},
        {"prompt": "A", "heard": "I", "correct": False, "margin": 1, "distance": 20, "winner_role": "loud"},
        {"prompt": "O", "heard": "O", "correct": True,  "margin": 9, "distance": 14, "winner_role": "high"},
    ]
    exp = benchmark_metrics(trials)["exposure"]
    assert exp["I:loud"] == {"correct": 2, "wrong": 1, "false_rate": round(1 / 3, 2),
                             "avg_wrong_margin": 1.0, "risk": 0.3}
    assert exp["O:high"] == {"correct": 1, "wrong": 0, "false_rate": 0.0,
                             "avg_wrong_margin": 0.0, "risk": 0.0}


def test_exposure_risk_weights_confident_wrongs_higher():
    # I:loud caught one confident wrong (margin 11) and one coin-flip (margin 1) + one correct
    trials = [
        {"prompt": "A", "heard": "I", "correct": False, "margin": 11, "distance": 16, "winner_role": "loud"},
        {"prompt": "E", "heard": "I", "correct": False, "margin": 1,  "distance": 20, "winner_role": "loud"},
        {"prompt": "I", "heard": "I", "correct": True,  "margin": 8,  "distance": 12, "winner_role": "loud"},
    ]
    e = benchmark_metrics(trials)["exposure"]["I:loud"]
    assert e["wrong"] == 2 and e["correct"] == 1
    assert e["avg_wrong_margin"] == 6.0                  # (11 + 1) / 2
    assert e["false_rate"] == round(2 / 3, 2)
    assert e["risk"] == round(round(2 / 3, 2) * 6.0, 1)  # 0.67 * 6 = 4.0 (confident wrongs dominate)


def test_benchmark_metrics_fragile_counts_only_corrects():
    trials = [
        {"prompt": "U", "heard": "U", "correct": True,  "margin": 0.1, "distance": 32.0},  # fragile + far
        {"prompt": "A", "heard": "A", "correct": True,  "margin": 1.5, "distance": 14.0},  # margin<2
        {"prompt": "O", "heard": "O", "correct": True,  "margin": 8.0, "distance": 13.0},  # healthy
        {"prompt": "E", "heard": "A", "correct": False, "margin": 0.2, "distance": 24.0},  # WRONG -> excluded
    ]
    f = benchmark_metrics(trials)["fragile"]
    assert f["margin_lt1"] == 1        # only the correct U(0.1); the wrong E(0.2) is excluded
    assert f["margin_lt2"] == 2        # U(0.1) + A(1.5)
    assert f["distance_gt25"] == 1     # U(32.0); E(24.0) is wrong so excluded


def test_benchmark_trial_reprompts_on_slip_then_counts_valid():
    caps = iter([("X", 0.5, 0.4), ("Y", 0.5, 0.4)])               # 1st is a slip, 2nd is valid
    typed = iter(["o", "a"])                                       # slip 'o' (vs prompt a), then 'a'
    res = iter([_res("o", True, [("o", 10.0), ("a", 12.0)]),
                _res("a", True, [("a", 9.0), ("o", 15.0)])])
    t = benchmark_trial(
        "a", "normal",
        capture=lambda l, s: next(caps),
        feats=lambda seg, dur: seg.encode(),
        enrolled={"x": [b"_"]}, matcher=None,
        ask_typed=lambda p: next(typed),
        recognize_fn=lambda blob, enr, m: next(res),
        emit=lambda *a: None)
    assert t == {"prompt": "A", "style": "normal", "heard": "A", "correct": True,
                 "margin": 6.0, "distance": 9.0, "winner_role": None, "peak": 0.5}


def test_benchmark_trial_reports_winning_template_role():
    class FakeM:
        def distance(self, q, b):
            return float(b[0])                       # blob's first byte == its distance

    # heard token 'a'; its role-templates: normal(dist 20), quiet(dist 12) -> quiet is nearest
    enrolled_roles = {"a": [("normal", bytes([20])), ("quiet", bytes([12]))]}
    t = benchmark_trial(
        "a", "normal",
        capture=lambda l, s: ("X", 0.5, 0.4),
        feats=lambda seg, dur: b"Q",
        enrolled={"a": [b"_"]}, matcher=FakeM(),
        ask_typed=lambda p: "a",
        enrolled_roles=enrolled_roles,
        recognize_fn=lambda blob, enr, m: _res("a", True, [("a", 12.0), ("o", 20.0)]),
        emit=lambda *a: None)
    assert t["winner_role"] == "quiet"               # the nearest 'a' template role is reported


def test_benchmark_trial_on_confirm_fires_once_only_on_confirmed_capture():
    # --save-raw sink: on_confirm must fire exactly once, AFTER the typed-confirm, and NOT on the slip.
    caps = iter([("X", 0.5, 0.4), ("Y", 0.5, 0.4)])               # 1st slip, 2nd confirmed
    typed = iter(["o", "a"])                                       # slip 'o', then confirm 'a'
    res = iter([_res("o", True, [("o", 10.0), ("a", 12.0)]),
                _res("a", True, [("a", 9.0), ("o", 15.0)])])
    confirmed = []
    benchmark_trial(
        "a", "normal",
        capture=lambda l, s: next(caps),
        feats=lambda seg, dur: seg.encode(),
        enrolled={"x": [b"_"]}, matcher=None,
        ask_typed=lambda p: next(typed),
        on_confirm=lambda l, s: confirmed.append((l, s)),
        recognize_fn=lambda blob, enr, m: next(res),
        emit=lambda *a: None)
    assert confirmed == [("a", "normal")]                         # exactly once; the slip did NOT commit


def test_benchmark_trial_wrong_on_valid_counts_with_no_recognition_retry():
    calls = [0]

    def rec(blob, enr, m):
        calls[0] += 1
        return _res("o", True, [("o", 10.0), ("a", 12.0)])       # heard O, prompt A -> WRONG

    t = benchmark_trial(
        "a", "normal",
        capture=lambda l, s: ("X", 0.5, 0.4),
        feats=lambda seg, dur: b"X",
        enrolled={}, matcher=None,
        ask_typed=lambda p: "a",                                 # typed matches prompt -> valid trial
        recognize_fn=rec, emit=lambda *a: None)
    assert t["correct"] is False and t["heard"] == "O"
    assert calls[0] == 1                                          # NO recognition retry on a valid wrong


# ── 1b peak instrumentation: capture-peak distribution + provisional F004 faint count ────────
def test_benchmark_metrics_peak_distribution_and_faint_count():
    trials = [
        {"prompt": "U", "heard": "A", "correct": False, "margin": 1.0, "peak": 0.0143},   # faint
        {"prompt": "U", "heard": "A", "correct": False, "margin": 2.0, "peak": 0.0200},   # faint
        {"prompt": "A", "heard": "A", "correct": True, "margin": 5.0, "peak": 0.7768},    # clean
    ]
    m = benchmark_metrics(trials)
    assert m["peaks"]["n"] == 3
    assert m["peaks"]["min"] == 0.0143 and m["peaks"]["max"] == 0.7768   # 4-decimal precision preserved
    assert m["faint"] == 2                                               # 2 captures below FAINT_PEAK_WATCH (0.05)
    assert FAINT_PEAK_WATCH == 0.05


def test_benchmark_metrics_without_peak_key_is_backward_compatible():
    trials = [{"prompt": "A", "heard": "A", "correct": True, "margin": 5.0}]   # legacy trial: no peak
    m = benchmark_metrics(trials)
    assert m["peaks"] == {"n": 0} and m["faint"] == 0                    # absent peak -> no distribution, no crash


def test_dump_query_mfcc_appends_peak_as_sixth_column(tmp_path):
    import numpy as np

    from infrastructure.acoustic import _FEAT_DIM
    blob = np.zeros((2, _FEAT_DIM), dtype="float32").tobytes()
    _dump_query_mfcc(tmp_path, "u", "quiet", blob, heard="A", correct=False, distance=15.7, peak=0.0143)
    line = (tmp_path / "all-queries.log").read_text(encoding="utf-8").strip()
    cols = line.split("\t")
    assert cols == ["u", "quiet", "A", "0", "15.70", "0.0143"]           # peak is the new 6th column
    assert (tmp_path / "all-mfcc" / "u_quiet.npy").exists()              # MFCC still dumped (features only, Rule 30)


def test_all_styles_pass_locks():
    assert evaluate_lock(set(STYLES)) is True


def test_exactly_min_pass_locks():
    assert evaluate_lock(set(STYLES[:MIN_PASS])) is True          # 6/7 -> lock


def test_below_min_pass_does_not_lock():
    assert evaluate_lock(set(STYLES[:MIN_PASS - 1])) is False     # 5/7 -> no lock


def test_empty_does_not_lock():
    assert evaluate_lock(set()) is False


def test_unknown_styles_do_not_count():
    # only real styles count toward the threshold
    assert evaluate_lock({"bogus1", "bogus2", "bogus3", "bogus4", "bogus5", "bogus6"}) is False


def test_seven_styles_defined():
    assert len(STYLES) == 7 and len(set(STYLES)) == 7
