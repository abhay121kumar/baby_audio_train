"""Loop v1 continual learning: guards G2/G4 (eligible), golden gate G3 (gate), consolidation. Pure/fakes."""
import pathlib
import sys

SCRIPTS = pathlib.Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from loop_learning import (MARGIN_LEARN_MAX, consolidate, eligible, gate, plan_commit,  # noqa: E402
                           promote_failures, score_hardset, simulate_commit_pool)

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


# ── F017: simulation/commit skew + hardset-eviction forgetting (2026-07-04) ───
def test_simulate_commit_pool_evicts_oldest_learned_at_cap():
    # 2 styles + 2 learned (at cap): committing a 3rd learned must evict the OLDEST learned — exactly
    # what upsert_bounded does (learned share a duplicated role at the lowest quality).
    meta = {"u": [("normal", b"S1"), ("loud", b"S2"), ("learned", b"OLD1"), ("learned", b"OLD2")]}
    pool = simulate_commit_pool(meta, "u", b"NEW", cap=2)
    assert pool["u"] == [b"S1", b"S2", b"OLD2", b"NEW"]          # OLD1 evicted; styles untouched


def test_simulate_commit_pool_no_eviction_under_cap():
    meta = {"u": [("normal", b"S1"), ("learned", b"OLD1")]}
    pool = simulate_commit_pool(meta, "u", b"NEW", cap=2)
    assert pool["u"] == [b"S1", b"OLD1", b"NEW"]                 # room in the cap -> pure addition


def test_gate_blocks_candidate_whose_eviction_breaks_the_hardset():
    # THE F017 reproduction: golden-neutral candidate, but its commit EVICTS the load-bearing learned
    # template -> hardset would drop 1->0 -> gate must DISCARD. (The old gate kept it: golden saw the
    # addition-only pool and the hardset was report-only — that is how today's proven faint-U coverage
    # was silently destroyed.)
    neutral = {"c1": {"correct": True, "tier": "T2", "style": "fast"}}
    meta = {"u": [("normal", b"S1"), ("learned", b"LOAD1"), ("learned", b"LOAD2")]}
    trial = simulate_commit_pool(meta, "u", b"NEW", cap=2)       # evicts LOAD1
    d = gate(b"NEW", "u", {"u": [b"S1", b"LOAD1", b"LOAD2"]}, None,
             lambda enr, m: neutral, _weighted,
             trial_pool=trial,
             hard_fn=lambda pool: 1 if b"LOAD1" in pool["u"] else 0,   # LOAD1 carries the hardset win
             hard_before=1)
    assert d["hard_after"] == 0 and d["keep"] is False           # G6 blocks the forgetting


def test_gate_keeps_candidate_when_hardset_holds():
    neutral = {"c1": {"correct": True, "tier": "T2", "style": "fast"}}
    meta = {"u": [("normal", b"S1"), ("learned", b"LOAD1")]}     # under cap -> no eviction
    trial = simulate_commit_pool(meta, "u", b"NEW", cap=2)
    d = gate(b"NEW", "u", {"u": [b"S1", b"LOAD1"]}, None,
             lambda enr, m: neutral, _weighted,
             trial_pool=trial,
             hard_fn=lambda pool: 1 if b"LOAD1" in pool["u"] else 0,
             hard_before=1)
    assert d["hard_after"] == 1 and d["keep"] is True


# ── C3 eviction policy (2026-07-04, pre-registered control confirmed) ─────────
def test_plan_commit_evicts_least_load_bearing_learned():
    # U loads were 9/3/0/1; oldest-first evicted the '9' (froze U learning). With loads, the 0-win
    # template is the victim and the load-bearing one survives — the exact C3 scenario.
    meta = {"u": [("u:s1", "normal", b"S1"),
                  ("u:L1", "learned", b"L1"), ("u:L2", "learned", b"L2"),
                  ("u:L3", "learned", b"L3"), ("u:L4", "learned", b"L4")]}
    pool, victim = plan_commit(meta, "u", b"NEW", cap=4,
                               loads={"u:L1": 9, "u:L2": 3, "u:L3": 0, "u:L4": 1})
    assert victim == "u:L3"                                       # least load-bearing, NOT the oldest
    assert pool["u"] == [b"S1", b"L1", b"L2", b"L4", b"NEW"]


def test_plan_commit_without_loads_falls_back_to_oldest():
    meta = {"u": [("u:s1", "normal", b"S1"),
                  ("u:L1", "learned", b"L1"), ("u:L2", "learned", b"L2"),
                  ("u:L3", "learned", b"L3"), ("u:L4", "learned", b"L4")]}
    pool, victim = plan_commit(meta, "u", b"NEW", cap=4)
    assert victim == "u:L1" and pool["u"] == [b"S1", b"L2", b"L3", b"L4", b"NEW"]


def test_consolidate_passes_gated_victim_to_commit():
    # gate/commit LOCKSTEP: the victim the gate simulated must be EXACTLY what commit deletes.
    neutral = {"c1": {"correct": True, "tier": "T2", "style": "fast"}}
    meta = {"u": [("u:s1", "normal", b"S1"),
                  ("u:L1", "learned", b"L1"), ("u:L2", "learned", b"L2"),
                  ("u:L3", "learned", b"L3"), ("u:L4", "learned", b"L4")]}
    committed = []
    consolidate(
        [{"n": 1, "truth": "u", "blob": b"NEW", "reason": "r", "state": "UNCERTAIN", "margin": 0.5}],
        {"u": [b"S1", b"L1", b"L2", b"L3", b"L4"]}, None, lambda enr, m: neutral, _weighted,
        commit_fn=lambda tok, blob, victim=None: committed.append((tok, victim)),
        meta_fn=lambda: meta,
        hard_fn=lambda pool: {"h1": True},
        loads_fn=lambda truth, correct: {"u:L1": 9, "u:L2": 3, "u:L3": 0, "u:L4": 1},
        emit=lambda *a: None)
    assert committed == [("u", "u:L3")]                           # the gated victim, verbatim


def test_gate_perclip_blocks_net_positive_trade_that_breaks_proven_clips():
    # loop-191814 reproduction: candidate fixes 2 open clips but BREAKS 1 proven clip -> net +1, yet the
    # per-clip G6 must DISCARD (count-based G6 kept it and traded away 3 proven Y clips that night).
    neutral = {"c1": {"correct": True, "tier": "T2", "style": "fast"}}
    before = {"p1": True, "o1": False, "o2": False}               # p1 proven; o1/o2 open targets
    after = {"p1": False, "o1": True, "o2": True}                 # net +1 but p1 regressed
    d = gate(b"NEW", "u", {"u": [b"U1"]}, None, lambda enr, m: neutral, _weighted,
             hard_fn=lambda pool: after, hard_before=before)
    assert d["hard_regressed"] == ["p1"] and d["keep"] is False   # proven clip loss -> BLOCK
    assert d["hard_before"] == 1 and d["hard_after"] == 2         # counts still reported


def test_gate_perclip_keeps_pure_gain():
    neutral = {"c1": {"correct": True, "tier": "T2", "style": "fast"}}
    before = {"p1": True, "o1": False}
    after = {"p1": True, "o1": True}                              # fixes the open clip, keeps the proven
    d = gate(b"NEW", "u", {"u": [b"U1"]}, None, lambda enr, m: neutral, _weighted,
             hard_fn=lambda pool: after, hard_before=before)
    assert d["hard_regressed"] == [] and d["keep"] is True


def test_promote_failures_skips_kept_noise_and_duplicates(tmp_path):
    # F018: auto-promotion — kept-turn captures (templates) and noise/OOV truths excluded; idempotent.
    import numpy as np
    dump = tmp_path / "dump"
    hard = tmp_path / "hard"
    dump.mkdir()
    arr = np.zeros((3, 24), dtype="float32")
    np.save(dump / "wrong_5_i_y.npy", arr)                       # eligible
    np.save(dump / "wrong_7_i_y.npy", arr)                       # KEPT -> contamination, skip
    np.save(dump / "wrong_9_nothing, only noise_a.npy", arr)     # noise truth -> skip
    ids = promote_failures(dump, hard, kept_turns={7}, session_tag="s1", emit=lambda *a: None)
    assert ids == ["h_i_s1_n5"]
    assert (hard / "clips" / "h_i_s1_n5.npy").exists()
    ids2 = promote_failures(dump, hard, kept_turns={7}, session_tag="s1", emit=lambda *a: None)
    assert ids2 == []                                            # idempotent: no duplicates
    manifest = (hard / "manifest.csv").read_text(encoding="utf-8")
    assert manifest.count("h_i_s1_n5") == 1 and "n7" not in manifest


def test_learned_cap_4_default_no_eviction_at_three_learned():
    # cap raised 2->4 (loop-164507 evidence): with 3 learned, a 4th commits WITHOUT eviction
    from loop_learning import LEARNED_CAP
    assert LEARNED_CAP == 4
    meta = {"u": [("normal", b"S1"), ("learned", b"L1"), ("learned", b"L2"), ("learned", b"L3")]}
    pool = simulate_commit_pool(meta, "u", b"NEW")               # default cap
    assert pool["u"] == [b"S1", b"L1", b"L2", b"L3", b"NEW"]     # room at 4 -> pure addition
    meta["u"].append(("learned", b"L4"))
    pool = simulate_commit_pool(meta, "u", b"NEW")               # at cap -> oldest learned evicted
    assert pool["u"] == [b"S1", b"L2", b"L3", b"L4", b"NEW"]


def test_consolidate_reuses_gate_eval_when_pool_matches_simulation():
    # SPEED fix: when the reloaded DB pool matches the simulated trial shape, the gate's own eval is
    # reused as the next baseline — evaluate_fn must run ONCE for the initial baseline + ONCE per gate,
    # NOT again after each keep.
    neutral = {"c1": {"correct": True, "tier": "T2", "style": "fast"}}
    calls = []

    def eval_fn(enr, m):
        calls.append(1)
        return neutral
    meta = {"u": [("u:s1", "normal", b"S1")]}
    trial_shape_pool = {"u": [b"S1", b"NEW"]}                     # what the DB "holds" after commit
    consolidate(
        [{"n": 1, "truth": "u", "blob": b"NEW", "reason": "r", "state": "UNCERTAIN", "margin": 0.5}],
        {"u": [b"S1"]}, None, eval_fn, _weighted,
        commit_fn=lambda tok, blob, victim=None: None,
        meta_fn=lambda: meta,
        db_reload_fn=lambda: trial_shape_pool, emit=lambda *a: None)
    assert len(calls) == 2                                        # baseline + the single gate; NO post-keep re-eval


def test_consolidate_reloads_ground_truth_pool_after_commit():
    # F017: after a commit, the pool must be RE-READ from the DB (ground truth), never carried from the
    # simulation. The db_reload_fn marker pool must be what the next candidate is gated against.
    neutral = {"c1": {"correct": True, "tier": "T2", "style": "fast"}}
    seen_pools = []

    def eval_fn(enr, m):
        seen_pools.append(enr)
        return neutral
    marker = {"u": [b"DB-TRUTH"]}
    consolidate(
        [{"n": 1, "truth": "u", "blob": b"K1", "reason": "r", "state": "UNCERTAIN", "margin": 0.5},
         {"n": 2, "truth": "u", "blob": b"K2", "reason": "r", "state": "UNCERTAIN", "margin": 0.5}],
        {"u": [b"U1"]}, None, eval_fn, _weighted,
        commit_fn=lambda tok, blob: None,
        db_reload_fn=lambda: marker, emit=lambda *a: None)
    assert marker in seen_pools                                   # 2nd candidate judged on DB ground truth
