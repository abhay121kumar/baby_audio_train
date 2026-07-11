#!/usr/bin/env python
r"""EXP-05: distinguish Hyp A (coverage/decision-limited) vs Hyp B (representation-limited) per wall pair,
on EXISTING data (no new data collected). Uses the left-tail distance distribution F(d)=P(D<d).
Two data-free proofs:
  (1) AUC = P(D_within < D_between)  -> representation separability, decision-rule-independent.
       ~0.5 = representation blind (B); ->1 = info present (A/C).
  (2) subsample learning curve acc(k prototypes/class) -> marginal value of coverage.
       still rising = coverage-limited (A); plateaued = data won't help (B/C).
READ-ONLY frozen matcher + DBs. Prints + writes exp05_summary.txt (E:).
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research" / "functionals"))
from infrastructure.acoustic import MfccDtwMatcher  # noqa: E402  (frozen, READ-ONLY)
from _loader import load_templates  # noqa: E402

m = MfccDtwMatcher(use_cmn=False)
np.random.seed(0)
OUT = []


def line(s):
    OUT.append(s); print(s)


def pair(db, t1, t2, name):
    temps = [x for x in load_templates(str(ROOT / db)) if x["token"] in (t1, t2)]
    lab = np.array([x["token"] for x in temps])
    feats = [np.ascontiguousarray(x["traj"].astype("float32")).tobytes() for x in temps]
    n = len(temps)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = m.distance(feats[i], feats[j])
    within = np.array([M[i, j] for i in range(n) for j in range(i + 1, n) if lab[i] == lab[j]])
    between = np.array([M[i, j] for i in range(n) for j in range(i + 1, n) if lab[i] != lab[j]])
    auc = float(np.mean(within[:, None] < between[None, :]))           # P(within<between)
    # min-margin LOO error (whole set)
    err = 0
    for i in range(n):
        same = [M[i, j] for j in range(n) if j != i and lab[j] == lab[i]]
        diff = [M[i, j] for j in range(n) if lab[j] != lab[i]]
        if min(diff) < min(same):
            err += 1
    # learning curve
    per = {t: [i for i in range(n) if lab[i] == t] for t in (t1, t2)}
    kmax = min(len(per[t1]), len(per[t2])) - 1
    curve = []
    for k in range(1, kmax + 1):
        accs = []
        for _ in range(400):
            proto = set()
            for t in (t1, t2):
                proto |= set(np.random.choice(per[t], k, replace=False))
            c = t0 = 0
            for i in range(n):
                if i in proto:
                    continue
                best = min(proto, key=lambda j: M[i, j])
                c += lab[best] == lab[i]; t0 += 1
            if t0:
                accs.append(c / t0)
        curve.append((k, float(np.mean(accs))))
    slope = curve[-1][1] - curve[-2][1] if len(curve) >= 2 else 0.0
    line("\n=== %s (%s vs %s, n=%d) ===" % (name, t1.upper(), t2.upper(), n))
    line("  distance CDF: within  median=%.1f  p10=%.1f  | between median=%.1f  p10=%.1f"
         % (np.median(within), np.percentile(within, 10), np.median(between), np.percentile(between, 10)))
    line("  (1) representation separability AUC P(within<between) = %.3f   [0.5=blind, 1=separable]" % auc)
    line("  min-margin LOO error = %d/%d = %.0f%%" % (err, n, 100 * err / n))
    line("  (2) learning curve acc(k prototypes/class): " + "  ".join("k%d=%.0f%%" % (k, 100 * a) for k, a in curve))
    line("      slope at top (k_max vs k_max-1) = %+.1f pts" % (100 * slope))
    # verdict
    if auc < 0.65:
        v = "B representation-limited (distances barely ordered; coverage/rule cannot separate)"
    elif slope > 0.02:
        v = "A coverage-limited (curve still rising -> more renditions via the loop would help; NOT big-data)"
    else:
        v = "A-plateau / C readout: info present (AUC ok) but curve flat -> decision-rule or metric, not raw data"
    line("  VERDICT: " + v)
    return auc, slope


def main():
    line("EXP-05  Hyp A (coverage) vs Hyp B (representation), via left-tail distance distribution. No new data.")
    pair("baby_state_stage_jkh.db", "y", "i", "Y/I")
    pair("baby_state_stage_jkh.db", "j", "k", "J/K")
    pair("baby_state_stage_eh.db", "s", "f", "S/F")
    (ROOT / "research" / "functionals" / "exp05_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
