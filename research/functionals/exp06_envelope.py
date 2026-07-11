#!/usr/bin/env python
r"""EXP-06: TEST the user's order-statistics theory of prototype recognition.
Claim: the learning curve acc(k) is governed by the LEFT-TAIL distance CDFs via extreme-value order statistics
       P(min_k D_w < min_k D_b), NOT by the representation or the mean. If the ANALYTIC prediction from the raw
       within/between distance distributions matches the MEASURED subsample curve -> theory confirmed.
Also: hazard/left-tail amplifiable mass per family; and the 'lower-envelope' fact (how few prototypes are active).
READ-ONLY frozen matcher + DBs. Prints + writes exp06_summary.txt (E:).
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
    lab = np.array([x["token"] for x in temps])
    feats = [np.ascontiguousarray(x["traj"].astype("float32")).tobytes() for x in temps]
    n = len(temps)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = m.distance(feats[i], feats[j])
    per = {t: [i for i in range(n) if lab[i] == t] for t in (t1, t2)}
    W = np.array([M[i, j] for i in range(n) for j in range(i + 1, n) if lab[i] == lab[j]])
    B = np.array([M[i, j] for i in range(n) for j in range(i + 1, n) if lab[i] != lab[j]])
    kmax = min(len(per[t1]), len(per[t2])) - 1

    # MEASURED subsample curve (real prototype structure)
    measured = []
    for k in range(1, kmax + 1):
        accs = []
        for _ in range(400):
            proto = set()
            for t in (t1, t2):
                proto |= set(np.random.choice(per[t], k, replace=False))
            c = tot = 0
            for i in range(n):
                if i in proto:
                    continue
                best = min(proto, key=lambda j: M[i, j])
                c += lab[best] == lab[i]; tot += 1
            if tot:
                accs.append(c / tot)
        measured.append(np.mean(accs))

    # ANALYTIC prediction from raw CDFs: P(min of k W-draws < min of k B-draws), pooled-iid order statistics
    predicted = []
    for k in range(1, kmax + 1):
        T = 8000
        mw = np.min(np.random.choice(W, size=(T, k)), axis=1)
        mb = np.min(np.random.choice(B, size=(T, k)), axis=1)
        predicted.append(float(np.mean(mw < mb)))

    mae = np.mean(np.abs(np.array(measured) - np.array(predicted)))

    # left-tail amplifiable mass (the 'gain'): fraction of within below a typical small between
    p10b, p25b = np.percentile(B, 10), np.percentile(B, 25)
    amp10 = float(np.mean(W < p10b)); amp25 = float(np.mean(W < p25b))

    # lower-envelope fact: for each query, how many prototypes within +2.0 of the winner (the 'active' set)
    active = []
    for i in range(n):
        d = np.array([M[i, j] for j in range(n) if j != i])
        active.append(int(np.sum(d <= d.min() + 2.0)))
    line("\n=== %s (%s/%s, n=%d) ===" % (name, t1.upper(), t2.upper(), n))
    line("  k:        " + "  ".join("%2d" % k for k in range(1, kmax + 1)))
    line("  measured: " + "  ".join("%2.0f" % (100 * a) for a in measured))
    line("  PREDICTED:" + "  ".join("%2.0f" % (100 * a) for a in predicted) + "   <- 1-(1-F)^n order-stat model")
    line("  curve-fit MAE (measured vs order-stat prediction) = %.1f pts" % (100 * mae))
    line("  left-tail amplifiable mass: P(D_w<p10(D_b))=%.2f  P(D_w<p25(D_b))=%.2f  (higher=coverage amplifies more)"
         % (amp10, amp25))
    line("  lower-envelope: mean active prototypes within +2.0 of winner = %.1f of %d (only the envelope matters)"
         % (np.mean(active), n - 1))
    return mae


def main():
    line("EXP-06  Does 1-(1-F)^n (left-tail order statistics) PREDICT the learning curves? (user's theory)")
    maes = []
    maes.append(analyze("baby_state_stage_eh.db", "s", "f", "S/F"))
    maes.append(analyze("baby_state_stage_jkh.db", "j", "k", "J/K"))
    maes.append(analyze("baby_state_stage_jkh.db", "y", "i", "Y/I"))
    line("\nOVERALL fit: mean curve MAE = %.1f pts. Small MAE => the order-statistic left-tail model GOVERNS the"
         " learning curve (representation-independent)." % (100 * np.mean(maes)))
    (ROOT / "research" / "functionals" / "exp06_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
