"""OFFLINE FULL-SET re-score (Step 1 gate; read-only; Rule 1 E: only; Rule 30 features-only).

Run AFTER a `--dump-all` benchmark: re-scores ALL dumped query MFCCs against the real DB templates
under min / mean2 / mean3 / median / trimmed, and reports per-rule accuracy PLUS the decisive
regression check: which queries that `min` got RIGHT a rule would get WRONG (regressions), and which
`min` got WRONG a rule would FIX (recoveries). Switch the aggregator ONLY if recoveries >= regressions
with zero (or acceptable, justified) regressions.

Usage:  python .tmp\rescore_all.py  <debug-dir-name e.g. debug-20260629-HHMMSS>
"""
import pathlib
import sys

ROOT = pathlib.Path(r"E:\personal_project_2.o\baby_ai")
sys.path.insert(0, str(ROOT))

import numpy as np
from infrastructure.acoustic import MfccDtwMatcher
from storage.connection import SqliteDatabase
from storage.repositories import AcousticMemoryRepo

REJECT = 35.0
RULES = ["min", "mean2", "mean3", "median", "trimmed"]

dbg = sys.argv[1] if len(sys.argv) > 1 else None
if not dbg:
    cands = sorted((ROOT / "logs").glob("debug-*/all-mfcc"))
    if not cands:
        print("no all-mfcc dir found; run a --dump-all benchmark first"); sys.exit(1)
    ALL = cands[-1]
else:
    ALL = ROOT / "logs" / dbg / "all-mfcc"
print(f"re-scoring queries in: {ALL}")

matcher = MfccDtwMatcher(use_cmn=False)
db = SqliteDatabase(str(ROOT / "baby_state.db"))
conn = db.connection()
acoustic = AcousticMemoryRepo(conn)
tokens = [r[0] for r in conn.execute("SELECT DISTINCT token_id FROM acoustic_memory").fetchall()]
enrolled = {t: [x.vector_blob for x in acoustic.list_for_token(t)] for t in tokens}


def agg(dists, rule):
    d = sorted(dists)
    return {"min": d[0], "mean2": float(np.mean(d[:2])), "mean3": float(np.mean(d[:3])),
            "median": float(np.median(d)), "trimmed": float(np.mean(d[:-1])) if len(d) > 1 else d[0]}[rule]


def decide(qblob, rule):
    best_tok, best = None, float("inf")
    for tok, blobs in enrolled.items():
        s = agg([matcher.distance(qblob, b) for b in blobs], rule)
        if s < best:
            best, best_tok = s, tok
    return best_tok, best


npys = sorted(ALL.glob("*.npy"))
print(f"queries: {len(npys)}  templates: " + ", ".join(f"{t}={len(enrolled[t])}" for t in sorted(enrolled)))

results = {}  # rule -> {query: (winner, score, ok)}
for rule in RULES:
    res = {}
    for npy in npys:
        prompt = npy.stem.split("_")[0]
        q = np.load(npy).astype("float32").tobytes()
        tok, score = decide(q, rule)
        res[npy.stem] = (tok, score, (score <= REJECT and tok == prompt))
    results[rule] = res

print("\n" + "rule".ljust(10) + "correct/N".ljust(14) + "vs-min recoveries".ljust(20) + "vs-min REGRESSIONS")
print("-" * 70)
base = results["min"]
for rule in RULES:
    res = results[rule]
    correct = sum(1 for v in res.values() if v[2])
    recov = [k for k in res if res[k][2] and not base[k][2]]
    regr = [k for k in res if base[k][2] and not res[k][2]]
    print(f"{rule:<10}{f'{correct}/{len(npys)}':<14}{str(len(recov)):<20}{len(regr)}")
    if rule != "min":
        if recov:
            print("           recovered: " + ", ".join(recov))
        if regr:
            print("           REGRESSED: " + ", ".join(
                f"{k}(min:{base[k][0].upper()}{base[k][1]:.0f}->{rule}:{res[k][0].upper()}{res[k][1]:.0f})" for k in regr))
