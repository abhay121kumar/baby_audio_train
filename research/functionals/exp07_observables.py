#!/usr/bin/env python
r"""EXP-07: NEW OBSERVABLES (not raw distance) to explain the Y/I iid-violation WITHOUT assuming a cause.
Per family (S/F, J/K, Y/I) measure:
  (O1) active-set size |A(x)| = #prototypes within D_min+eps of the winner  -> AMBIGUITY via competition.
  (O2) effective rank of the within-class kernel (participation ratio)      -> INDEPENDENCE/redundancy.
  (O3) within-class 2-split separation ratio                                -> MULTIMODAL attractors.
  (O4) envelope-relevance = fraction of prototypes that are EVER a LOO winner -> redundant vs envelope-shaping.
These disambiguate the 5 candidate causes of the iid failure. READ-ONLY. Prints + writes exp07_summary.txt.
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
OUT = []
EPS = 1.5


def line(s):
    OUT.append(s); print(s)


def eff_rank(D):
    if D.shape[0] < 2:
        return 1.0
    sig = np.median(D[D > 0]) or 1.0
    K = np.exp(-D / sig)
    w = np.clip(np.linalg.eigvalsh(K), 0, None)
    return float((w.sum() ** 2) / (np.sum(w ** 2) + 1e-12))


def split_ratio(D):
    n = D.shape[0]
    if n < 4:
        return 1.0
    best = 1.0
    for a in range(n):
        for b in range(a + 1, n):
            assign = (D[:, a] > D[:, b]).astype(int)  # 0->closer to a
            g0 = [i for i in range(n) if assign[i] == 0]
            g1 = [i for i in range(n) if assign[i] == 1]
            if len(g0) < 2 or len(g1) < 2:
                continue
            win = np.mean([D[i, j] for i in g0 for j in g0 if i < j] +
                          [D[i, j] for i in g1 for j in g1 if i < j])
            btw = np.mean([D[i, j] for i in g0 for j in g1])
            if win > 0:
                best = max(best, btw / win)
    return best


def analyze(db, t1, t2, name):
    temps = [x for x in load_templates(str(ROOT / db)) if x["token"] in (t1, t2)]
    lab = np.array([x["token"] for x in temps])
    feats = [np.ascontiguousarray(x["traj"].astype("float32")).tobytes() for x in temps]
    n = len(temps)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = m.distance(feats[i], feats[j])
    # O1 active-set + correctness
    act, act_wrong, winners = [], [], set()
    for i in range(n):
        d = np.array([(M[i, j], j) for j in range(n) if j != i], dtype=object)
        dd = np.array([M[i, j] for j in range(n) if j != i])
        idx = [j for j in range(n) if j != i]
        dmin = dd.min()
        act.append(int(np.sum(dd <= dmin + EPS)))
        win_j = idx[int(dd.argmin())]
        winners.add(win_j)
        same = [M[i, j] for j in idx if lab[j] == lab[i]]
        diff = [M[i, j] for j in idx if lab[j] != lab[i]]
        if min(diff) < min(same):
            act_wrong.append(int(np.sum(dd <= dmin + EPS)))
    # O2/O3 per class
    er, sr = {}, {}
    for t in (t1, t2):
        idx = [i for i in range(n) if lab[i] == t]
        D = M[np.ix_(idx, idx)]
        er[t] = eff_rank(D) / len(idx)      # normalized 0..1
        sr[t] = split_ratio(D)
    ever = len(winners) / n
    line("\n=== %s (%s/%s, n=%d) ===" % (name, t1.upper(), t2.upper(), n))
    line("  O1 active-set |A(x)| mean=%.1f (all)  %.1f (on wrong queries)  [larger=more competition/ambiguity]"
         % (np.mean(act), np.mean(act_wrong) if act_wrong else float('nan')))
    line("  O2 effective-rank/n:  %s=%.2f  %s=%.2f   [low=redundant/correlated coverage]"
         % (t1.upper(), er[t1], t2.upper(), er[t2]))
    line("  O3 within 2-split ratio: %s=%.2f  %s=%.2f   [>~1.3=multimodal attractors]"
         % (t1.upper(), sr[t1], t2.upper(), sr[t2]))
    line("  O4 envelope-relevance: %.0f%% of prototypes are EVER a winner  [low=redundant, sculptable]"
         % (100 * ever))


def main():
    line("EXP-07  NEW OBSERVABLES (competition, independence, multimodality, envelope-relevance) — not raw distance")
    analyze("baby_state_stage_eh.db", "s", "f", "S/F")
    analyze("baby_state_stage_jkh.db", "j", "k", "J/K")
    analyze("baby_state_stage_jkh.db", "y", "i", "Y/I")
    (ROOT / "research" / "functionals" / "exp07_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
