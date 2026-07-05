#!/usr/bin/env python
r"""INDEPENDENT MATH VERIFICATION (2026-07-04, user challenge: "margin and distance calculation is wrong").

Session 195428 kept 0 candidates -> the template DB is IDENTICAL to what the live session used.
So: re-run the EXACT pipeline (dumped MFCC -> recognize()) on every dumped wrong-turn capture and
compare dist/margin to the values the live loop logged. Match = the math is verified end-to-end.
Also: margin histograms (correct vs wrong) across ALL five loop sessions -> is MARGIN_LEARN_MAX=3.0
defensible? (advisor Q16-20). Read-only.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from core.domain.recognition import recognize  # noqa: E402 -- THE production producer
from eval_golden import load_db  # noqa: E402
from infrastructure.acoustic import MfccDtwMatcher  # noqa: E402

matcher = MfccDtwMatcher(use_cmn=False)
enrolled = load_db(str(ROOT / "baby_state_learn.db"))

# logged values parsed from logs/loop-recognitions-20260704-195428.log for turns with dumps
log = {}
for line in open(ROOT / "logs" / "loop-recognitions-20260704-195428.log", encoding="utf-8"):
    p = line.strip().split("\t")
    if p[0].isdigit():
        log[int(p[0])] = {"heard": p[1], "dist": float(p[3]), "margin": float(p[4])}

print("A) EXACT RECOMPUTATION vs live log (turn: logged dist/margin -> recomputed dist/margin)")
dump = ROOT / "logs" / "loop-debug-20260704-195428"
n_match = n_tot = 0
for p in sorted(dump.glob("wrong_*.npy"), key=lambda x: int(x.stem.split("_")[1])):
    turn = int(p.stem.split("_")[1])
    if turn not in log:
        continue
    blob = np.load(p).astype("float32").tobytes()
    r = recognize(blob, enrolled, matcher)
    m = r.margin if r.margin != float("inf") else -1.0
    ok = abs(r.best_distance - log[turn]["dist"]) < 0.05 and abs(m - log[turn]["margin"]) < 0.05
    n_match += ok
    n_tot += 1
    print(f"   t{turn:3}  logged {log[turn]['heard']:2} {log[turn]['dist']:5.1f}/{log[turn]['margin']:4.1f}"
          f"   recomputed {(r.best_token or '?').upper():2} {r.best_distance:5.1f}/{m:4.1f}   {'MATCH' if ok else 'MISMATCH'}")
print(f"   => {n_match}/{n_tot} exact matches\n")

print("B) MARGIN DISTRIBUTIONS across all 5 loop sessions (advisor Q19: correct vs wrong)")
allc, allw = [], []
for f in sorted(ROOT.glob("logs/loop-recognitions-*.log")):
    for line in open(f, encoding="utf-8"):
        p = line.strip().split("\t")
        if not p[0].isdigit() or len(p) < 8:
            continue
        truth = p[6].lower()
        if len(truth) != 1 or not truth.isalpha():
            continue
        (allc if p[7] == "1" else allw).append(float(p[4]))


def pct(xs):
    s = sorted(xs)
    q = lambda p: s[min(len(s) - 1, int(p * (len(s) - 1)))]
    return f"n={len(s)}  p25={q(.25):.1f}  median={q(.5):.1f}  p75={q(.75):.1f}  p90={q(.9):.1f}  max={s[-1]:.1f}"


print(f"   CORRECT turns: {pct(allc)}")
print(f"   WRONG   turns: {pct(allw)}")
for thr in (2.0, 3.0, 4.0):
    fw = sum(1 for m in allw if m < thr) / len(allw)
    fc = sum(1 for m in allc if m < thr) / len(allc)
    print(f"   margin<{thr}: catches {fw*100:.0f}% of wrongs, {fc*100:.0f}% of corrects")
