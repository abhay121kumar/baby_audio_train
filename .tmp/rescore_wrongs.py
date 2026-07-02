"""OFFLINE re-score experiment (read-only; Rule 1 E: only; Rule 30 features-only).

Takes the 7 dumped wrong-query MFCCs from run #5 and re-scores each against the REAL DB
templates under different per-token aggregators, to measure: would a robust scorer (avg/median
of a token's templates) fix the MATCHER-verdict failures that `min` caused?  No live capture,
no pipeline edit. Uses the exact same matcher + blob format as production.
"""
import pathlib
import sys

ROOT = pathlib.Path(r"E:\personal_project_2.o\baby_ai")
sys.path.insert(0, str(ROOT))

import numpy as np
from infrastructure.acoustic import MfccDtwMatcher
from storage.connection import SqliteDatabase
from storage.repositories import AcousticMemoryRepo

DEBUG = ROOT / "logs" / "debug-20260629-233025" / "wrong-mfcc"
REJECT = 35.0

matcher = MfccDtwMatcher(use_cmn=False)            # same as production vowel stage
db = SqliteDatabase(str(ROOT / "baby_state.db"))
conn = db.connection()
acoustic = AcousticMemoryRepo(conn)

# token -> list[(role, blob)]
tokens = [r[0] for r in conn.execute("SELECT DISTINCT token_id FROM acoustic_memory").fetchall()]
enrolled = {t: [(x.role, x.vector_blob) for x in acoustic.list_for_token(t)] for t in tokens}


def scorers(dists):
    """dists = sorted ascending list of a token's per-template DTW distances."""
    d = sorted(dists)
    return {
        "min": d[0],
        "mean2": float(np.mean(d[:2])),
        "mean3": float(np.mean(d[:3])),
        "median": float(np.median(d)),
        "trimmed": float(np.mean(d[:-1])) if len(d) > 1 else d[0],   # drop the single worst
    }


RULES = ["min", "mean2", "mean3", "median", "trimmed"]


def winner(query_blob, rule):
    best_tok, best_score = None, float("inf")
    for tok, tpls in enrolled.items():
        dists = [matcher.distance(query_blob, blob) for _, blob in tpls]
        s = scorers(dists)[rule]
        if s < best_score:
            best_score, best_tok = s, tok
    return best_tok, best_score


print(f"templates loaded: " + ", ".join(f"{t}={len(enrolled[t])}" for t in sorted(enrolled)))
print(f"{'query':<14}{'prompt':<8}" + "".join(f"{r:<16}" for r in RULES))
print("-" * (22 + 16 * len(RULES)))

flips = {r: 0 for r in RULES}
correct = {r: 0 for r in RULES}
for npy in sorted(DEBUG.glob("*.npy")):
    prompt = npy.stem.split("_")[0]
    arr = np.load(npy).astype("float32")
    qblob = arr.tobytes()
    row = f"{npy.stem:<14}{prompt.upper():<8}"
    for r in RULES:
        tok, score = winner(qblob, r)
        acc = score <= REJECT
        ok = acc and tok == prompt
        if ok:
            correct[r] += 1
        mark = "OK " if ok else ("rej" if not acc else "-> " + tok.upper())
        row += f"{mark} {tok.upper()}/{score:4.1f}".ljust(16)
    print(row)

print("-" * (22 + 16 * len(RULES)))
print(f"{'CORRECT / 7':<22}" + "".join(f"{str(correct[r]) + '/7':<16}" for r in RULES))
