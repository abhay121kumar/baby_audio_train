#!/usr/bin/env python
r"""EXP-10 ENVELOPE PERSISTENCE: structural (not instantaneous) prototype importance.
P_i = Pr(T_i is on the lower envelope = wins >=1 query) under random perturbations of the prototype set.
Q: are there HIDDEN-CRITICAL prototypes (never win in the full set, but win when competitors are removed)?
If yes, the learning rule must use persistence, not current-winner status. READ-ONLY. Prints + writes txt.
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research" / "functionals"))
from infrastructure.acoustic import MfccDtwMatcher  # noqa: E402
from _loader import load_templates  # noqa: E402

m = MfccDtwMatcher(use_cmn=False)
np.random.seed(0)
OUT = []


def line(s):
    OUT.append(s); print(s)


def analyze(db, t1, t2, name):
    temps = [x for x in load_templates(str(ROOT / db)) if x["token"] in (t1, t2)]
    lab = [t["token"] for t in temps]
    feats = [np.ascontiguousarray(x["traj"].astype("float32")).tobytes() for x in temps]
    n = len(temps)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = m.distance(feats[i], feats[j])
    # instantaneous winner share (full set)
    inst = np.zeros(n)
    for q in range(n):
        j = min((j for j in range(n) if j != q), key=lambda j: M[q, j])
        inst[j] += 1
    inst /= n
    # persistence under perturbation
    R = 800
    s = max(2, n // 2)
    inc = np.zeros(n); win = np.zeros(n)
    for _ in range(R):
        S = np.random.choice(n, s, replace=False)
        Sset = set(S.tolist())
        for i in S:
            inc[i] += 1
        wins = set()
        for q in range(n):
            if q in Sset:
                continue
            j = min(S, key=lambda j: M[q, j])
            wins.add(int(j))
        for i in wins:
            win[i] += 1
    P = win / np.maximum(inc, 1)
    corr = float(np.corrcoef(inst, P)[0, 1])
    hidden = [i for i in range(n) if inst[i] == 0 and P[i] > 0.5]
    dead = [i for i in range(n) if inst[i] == 0 and P[i] < 0.1]
    line("\n=== %s (%s/%s, n=%d) ===" % (name, t1.upper(), t2.upper(), n))
    line("  corr(instantaneous winner-share, persistence) = %.2f" % corr)
    line("  never-win-in-full-set: %d prototypes;  of those HIDDEN-CRITICAL (P>0.5)=%d, truly-DEAD (P<0.1)=%d"
         % (sum(1 for i in range(n) if inst[i] == 0), len(hidden), len(dead)))
    line("  => instantaneous 'ever-winner' UNDER-counts structural importance by %d prototype(s) here." % len(hidden))
    return len(hidden), len(dead), n


def main():
    line("EXP-10  envelope PERSISTENCE vs instantaneous winner (structural importance of prototypes)")
    tot_h = tot_d = tot_n = 0
    for db, a, b, nm in [("baby_state_stage_eh.db", "s", "f", "S/F"),
                         ("baby_state_stage_jkh.db", "j", "k", "J/K"),
                         ("baby_state_stage_jkh.db", "y", "i", "Y/I")]:
        h, d, n = analyze(db, a, b, nm)
        tot_h += h; tot_d += d; tot_n += n
    line("\nTOTAL: %d hidden-critical + %d truly-dead prototypes across %d -> the learning rule should keep by"
         " PERSISTENCE (structural), prune only the truly-dead. 'Keep current winners' would wrongly drop the hidden."
         % (tot_h, tot_d, tot_n))
    (ROOT / "research" / "functionals" / "exp10_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
