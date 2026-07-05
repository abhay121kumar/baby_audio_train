#!/usr/bin/env python
r"""GATE POSITIVE CONTROLS (advisor Q32/Q33): prove the gate PASSES good candidates (0/12 != broken).

Control 1 (neutral-pass): a near-duplicate of an existing U template (+tiny noise). It can steal nothing
(it sits on an existing anchor) and fixes nothing -> a working gate must KEEP it.
Control 2 (useful-pass): the currently-WRONG hardset clip h2_u_n15 (truth U, heard E) used as a candidate
template -> a working gate should KEEP it iff it fixes clips without breaking proven ones; report which.
Read-only vs the real DB (no commits) — gate() is pure. Uses the same per-clip hard_fn as production.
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
from loop_learning import gate, score_hardset, simulate_commit_pool  # noqa: E402
from storage.connection import SqliteDatabase  # noqa: E402
from storage.repositories import AcousticMemoryRepo  # noqa: E402

OUT = open(ROOT / "logs" / "gate-control-20260704.log", "w", encoding="utf-8", buffering=1)


def log(*a):
    print(*a, file=OUT)


matcher = MfccDtwMatcher(use_cmn=False)
enrolled = load_db(str(ROOT / "baby_state_learn.db"))
hard_dir = ROOT / "eval" / "hard_v1"

conn = SqliteDatabase(str(ROOT / "baby_state_learn.db")).connection()
ac = AcousticMemoryRepo(conn)
toks = [r[0] for r in conn.execute("SELECT DISTINCT token_id FROM acoustic_memory").fetchall()]
meta = {t: [(x.role, x.vector_blob) for x in ac.list_for_token(t)] for t in toks}


_hard_cache = {}


def hard_fn(pool):
    key = id(pool)
    if key not in _hard_cache:
        _hard_cache[key] = {cid: ok for cid, truth, heard, ok
                            in score_hardset(hard_dir, pool, matcher)["details"]}
    return _hard_cache[key]


hard_before = hard_fn(enrolled)
baseline = evaluate(enrolled, matcher)                 # ONE shared golden baseline for both controls
log(f"hardset baseline: {sum(hard_before.values())}/{len(hard_before)}\n")

# ---- Control 1: near-duplicate of an existing U template ----
u0 = np.frombuffer(enrolled["u"][0], dtype="float32").reshape(-1, _FEAT_DIM).copy()
rng = np.random.default_rng(7)
dup = (u0 + rng.normal(0, 0.01, u0.shape).astype("float32")).astype("float32").tobytes()
d1 = gate(dup, "u", enrolled, matcher, evaluate, weighted, baseline=baseline,
          trial_pool=simulate_commit_pool(meta, "u", dup), hard_fn=hard_fn, hard_before=hard_before)
log(f"CONTROL 1 (near-duplicate U template + noise): keep={d1['keep']}  "
    f"(golden regressed={len(d1['regressed'])}, hardset {d1['hard_before']}->{d1['hard_after']}, "
    f"hard-regressed={len(d1['hard_regressed'])})")
log("   expectation: KEEP (harmless by construction). keep=False would mean the gate is broken.\n")

# ---- Control 2: a currently-WRONG hardset clip as candidate (truth U) ----
blob = np.load(hard_dir / "clips" / "h2_u_n15.npy").astype("float32").tobytes()
d2 = gate(blob, "u", enrolled, matcher, evaluate, weighted, baseline=baseline,
          trial_pool=simulate_commit_pool(meta, "u", blob), hard_fn=hard_fn, hard_before=hard_before)
fixed_clips = [cid for cid, ok in hard_fn(d2["trial"]).items()
               if ok and not hard_before.get(cid, False)]
log(f"CONTROL 2 (h2_u_n15, a real open U->E failure, as candidate): keep={d2['keep']}  "
    f"(golden regressed={len(d2['regressed'])}, hardset {d2['hard_before']}->{d2['hard_after']}, "
    f"hard-regressed={len(d2['hard_regressed'])})")
if fixed_clips:
    log(f"   clips it would permanently fix: {fixed_clips}")
log("DONE")
OUT.close()
