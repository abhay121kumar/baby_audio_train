"""Loop v1 continual learning: guards G2/G4 (eligible), golden gate G3 (gate), consolidation. Pure/fakes."""
import pathlib
import sys

SCRIPTS = pathlib.Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from loop_learning import MARGIN_LEARN_MAX, consolidate, eligible, gate, score_hardset  # noqa: E402

ENROLLED = {"a": [b"A1"], "u": [b"U1"]}


# ── G2 + G4: candidate eligibility ────────────────────────────────────────────
def test_oov_truth_never_learned_f013_guard():
    ok, reason = eligible("UNCERTAIN", 0.5, "s", ENROLLED, True)
    assert ok is False and "OOV" in reason                       # S->I case: logged, never learned


def test_no_features_not_learnable():
    assert eligible("REJECT", -1.0, "a", ENROLLED, False)[0] is False


def test_uncertain_mismatch_is_learnable():
    assert eligible("UNCERTAIN", 0.7, "u", ENROLLED, True)[0] is True      # session-1 n6 class


def test_reject_with_features_learnable_f004_lever():
    assert eligible("REJECT", -1.0, "a", ENROLLED, True)[0] is True        # faint/new rendition


def test_confident_thin_margin_learnable_but_high_margin_skipped():
    assert eligible("CONFIDENT", 2.6, "u", ENROLLED, True)[0] is True      # < MARGIN_LEARN_MAX
    ok, reason = eligible("CONFIDENT", 11.6, "u", ENROLLED, True)          # the n23 class
    assert ok is False and "suspicious" in reason
    assert MARGIN_LEARN_MAX == 3.0


# ── G3: golden gate ───────────────────────────────────────────────────────────
def _mk_eval(outcomes_by_ntemplates):
    """Fake evaluate: result depends on how many templates token 'u' has (simulates candidate effect)."""
    def evaluate(enrolled, matcher):
        return outcomes_by_ntemplates[len(enrolled["u"])]
    return evaluate


def _weighted(res):
    num = sum(3 for v in res.values() if v["correct"])
    return num, 3 * len(res)


def test_gate_keeps_when_fix_and_no_regression():
    before = {"c1": {"correct": False, "tier": "T3", "style": "quiet"},
              "c2": {"correct": True, "tier": "T1", "style": "normal"}}
    after = {"c1": {"correct": True, "tier": "T3", "style": "quiet"},        # candidate FIXED c1
             "c2": {"correct": True, "tier": "T1", "style": "normal"}}
    d = gate(b"NEW", "u", ENROLLED, None, _mk_eval({1: before, 2: after}), _weighted)
    assert d["keep"] is True and d["fixed"] == ["c1"] and d["regressed"] == []


def test_gate_blocks_on_t1_regression_even_if_weighted_up():
    before = {"c1": {"correct": False, "tier": "T3", "style": "quiet"},
              "c2": {"correct": False, "tier": "T3", "style": "low"},
              "c3": {"correct": True, "tier": "T1", "style": "normal"}}
    after = {"c1": {"correct": True, "tier": "T3", "style": "quiet"},
             "c2": {"correct": True, "tier": "T3", "style": "low"},
             "c3": {"correct": False, "tier": "T1", "style": "normal"}}      # T1 broken -> BLOCK
    d = gate(b"NEW", "u", ENROLLED, None, _mk_eval({1: before, 2: after}), _weighted)
    assert d["keep"] is False and d["t1_regressed"] == ["c3"]


def test_gate_blocks_on_weighted_decrease():
    before = {"c1": {"correct": True, "tier": "T2", "style": "fast"}}
    after = {"c1": {"correct": False, "tier": "T2", "style": "fast"}}        # net loss -> BLOCK
    d = gate(b"NEW", "u", ENROLLED, None, _mk_eval({1: before, 2: after}), _weighted)
    assert d["keep"] is False


# ── consolidation: kept candidates carry forward; discarded do not commit ─────
def test_consolidate_commits_only_kept_and_carries_memory_forward():
    before = {"c1": {"correct": False, "tier": "T3", "style": "quiet"}}
    after_good = {"c1": {"correct": True, "tier": "T3", "style": "quiet"}}
    evals = {1: before, 2: after_good, 3: before}                # 2nd candidate (3 templates) regresses
    committed = []
    results = consolidate(
        [{"n": 1, "truth": "u", "blob": b"GOOD", "reason": "r", "state": "UNCERTAIN", "margin": 0.5},
         {"n": 2, "truth": "u", "blob": b"BAD", "reason": "r", "state": "UNCERTAIN", "margin": 0.5}],
        {"a": [b"A1"], "u": [b"U1"]}, None, _mk_eval(evals), _weighted,
        commit_fn=lambda tok, blob: committed.append((tok, blob)), emit=lambda *a: None)
    assert committed == [("u", b"GOOD")]                          # only the gated-KEEP was persisted
    assert [r["keep"] for r in results] == [True, False]


# ── F014 hardset scorer (report-only usefulness measure) ──────────────────────
def test_score_hardset_scores_promoted_live_failures(tmp_path):
    import numpy as np
    clips = tmp_path / "clips"
    clips.mkdir()
    np.save(clips / "h1_u_x.npy", np.zeros((3, 24), dtype="float32"))
    (tmp_path / "manifest.csv").write_text("clip_id,truth,source,note\nh1_u_x,u,s,n\n", encoding="utf-8")

    class R:
        def __init__(self, tok):
            self.accepted, self.best_token = True, tok
    r = score_hardset(tmp_path, {"u": [b"_"]}, None, recognize_fn=lambda b, e, m: R("u"))
    assert (r["n"], r["correct"]) == (1, 1)
    r = score_hardset(tmp_path, {"u": [b"_"]}, None, recognize_fn=lambda b, e, m: R("a"))
    assert (r["n"], r["correct"]) == (1, 0)                       # heard a, truth u -> wrong


def test_score_hardset_empty_when_no_manifest(tmp_path):
    assert score_hardset(tmp_path, {}, None) == {"n": 0, "correct": 0, "details": []}
