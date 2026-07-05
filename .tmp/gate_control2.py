#!/usr/bin/env python
r"""GATE POSITIVE CONTROLS, corrected (2026-07-04). Writes to logs/gate-control2-20260704.log (E:).

C1b (valid harmless control): near-duplicate of an E template — E has a FREE learned slot (1/4 used)
     -> pure addition, no eviction -> a working gate MUST keep it.
C3  (pre-registered policy test): the U->E fixer (h2_u_n15) with LEAST-LOAD-BEARING eviction instead of
     oldest-first: attribute each correct U hardset clip to its winning template, evict the U-learned with
     the FEWEST wins, then gate the trial. PREDICTION: KEEP with ~6 fixes and ~0 regressions — evidence
     for changing the eviction victim rule. Read-only (no commits).
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from eval_golden import evaluate, load_db, weighted  # noqa: E402
from infrastructure.acoustic import MfccDtwMatcher, _FEAT_DIM  # noqa: E402
from loop_learning import gate, score_hardset  # noqa: E402
from storage.connection import SqliteDatabase  # noqa: E402
from storage.repositories import AcousticMemoryRepo  # noqa: E402

OUT = open(ROOT / "logs" / "gate-control2-20260704.log", "w", encoding="utf-8", buffering=1)


def log(*a):
    print(*a, file=OUT)


def fast_dtw(A, B):
    C = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    n, m = C.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        Di, Dp, Ci = D[i], D[i - 1], C[i - 1]
        for j in range(1, m + 1):
            Di[j] = Ci[j - 1] + min(Dp[j], Di[j - 1], Dp[j - 1])
    return float(D[n, m] / (n + m))


matcher = MfccDtwMatcher(use_cmn=False)
enrolled = load_db(str(ROOT / "baby_state_learn.db"))
hard_dir = ROOT / "eval" / "hard_v1"
conn = SqliteDatabase(str(ROOT / "baby_state_learn.db")).connection()
ac = AcousticMemoryRepo(conn)

_cache = {}


def hard_fn(pool):
    k = id(pool)
    if k not in _cache:
        _cache[k] = {cid: ok for cid, truth, heard, ok in score_hardset(hard_dir, pool, matcher)["details"]}
    return _cache[k]


hard_before = hard_fn(enrolled)
baseline = evaluate(enrolled, matcher)
log(f"hardset baseline: {sum(hard_before.values())}/{len(hard_before)}")

# ---- C1b: near-duplicate of an E template (E has a free learned slot -> NO eviction) ----
e0 = np.frombuffer(enrolled["e"][0], dtype="float32").reshape(-1, _FEAT_DIM).copy()
rng = np.random.default_rng(7)
dup = (e0 + rng.normal(0, 0.01, e0.shape).astype("float32")).astype("float32").tobytes()
trial1 = dict(enrolled)
trial1["e"] = list(trial1["e"]) + [dup]                 # pure addition (slot free -> commit == addition)
d1 = gate(dup, "e", enrolled, matcher, evaluate, weighted, baseline=baseline,
          trial_pool=trial1, hard_fn=hard_fn, hard_before=hard_before)
log(f"C1b near-dup E (free slot, no eviction): keep={d1['keep']}  "
    f"(golden regressed={len(d1['regressed'])}, hardset {d1['hard_before']}->{d1['hard_after']}, "
    f"hard-regressed={len(d1['hard_regressed'])})   EXPECT: keep=True")

# ---- C3: U->E fixer with LEAST-LOAD-BEARING eviction ----
u_tpls = [(t.template_id, t.role, np.frombuffer(t.vector_blob, "float32").reshape(-1, _FEAT_DIM))
          for t in ac.list_for_token("u")]
learned = [(tid, m) for tid, role, m in u_tpls if role == "learned"]
# attribute each currently-correct U-truth hardset clip to its winning U template
import csv
wins = {tid: 0 for tid, _ in learned}
with open(hard_dir / "manifest.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["truth"] != "u" or not hard_before.get(row["clip_id"], False):
            continue
        q = np.load(hard_dir / "clips" / f"{row['clip_id']}.npy").astype("float64")
        best = min(((fast_dtw(q, m), tid) for tid, role, m in u_tpls))
        if best[1] in wins:
            wins[best[1]] += 1
log(f"C3 U-learned load (hardset wins per template): { {t.split('-')[-1]: w for t, w in wins.items()} }")
victim = min(wins, key=wins.get)
blob = np.load(hard_dir / "clips" / "h2_u_n15.npy").astype("float32").tobytes()
trial3 = dict(enrolled)
keep_blobs = [t.vector_blob for t in ac.list_for_token("u") if t.template_id != victim]
trial3["u"] = keep_blobs + [blob]
d3 = gate(blob, "u", enrolled, matcher, evaluate, weighted, baseline=baseline,
          trial_pool=trial3, hard_fn=hard_fn, hard_before=hard_before)
fixed = [cid for cid, ok in hard_fn(trial3).items() if ok and not hard_before.get(cid, False)]
log(f"C3 U->E fixer, evicting LEAST-load-bearing ({victim.split('-')[-1]}, wins={wins[victim]}): "
    f"keep={d3['keep']}  (golden regressed={len(d3['regressed'])}, "
    f"hardset {d3['hard_before']}->{d3['hard_after']}, hard-regressed={len(d3['hard_regressed'])})")
log(f"   fixes: {fixed}")
log("DONE")
OUT.close()
