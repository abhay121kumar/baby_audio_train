#!/usr/bin/env python
r"""V2-physics EXP-20 — complementarity + McNemar + fusion-plausibility (isolated; CHARTER.md). 2026-07-05.
Advisor: the complementarity result is bigger than the accuracy result; quantify it, McNemar-test the tie,
and BEFORE building a hybrid, check: on DISAGREEMENTS, does the more-confident system tend to be right?

Reuses exp18 pipeline. For BW-formant-DTW and MFCC-DTW, per test clip: correct?, predicted, margin
(d_2nd-class - d_1st-class; larger = more confident). Then:
  A) contingency table + McNemar EXACT p (classifier-comparison test; advisor #1)
  B) ensemble metrics: disagreement rate, Q-statistic, double-fault, ORACLE ceiling (>=1 correct)
  C) fusion plausibility (advisor #4): on disagreement clips, z-score each system's margins, pick the
     higher-z-margin system; does that beat both singles? (a confidence-pick, NOT a trained hybrid)
Reads ONLY eval/v2_raw + frozen READ-ONLY. FAST FOREGROUND (E: only)."""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research" / "v2_physics"))

import numpy as np  # noqa: E402

from exp18_clean import LETTERS, build, dtw, load, sessions_full  # noqa: E402


def per_clip(train, test, kind, stats):
    tr = [(e[0], build(e, kind, *stats)) for e in train]
    corr, pred, margin, truth = [], [], [], []
    for e in test:
        yl = e[0]; q = build(e, kind, *stats)
        dcls = {}
        for L, r in tr:
            d = dtw(q, r)
            if d < dcls.get(L, np.inf):
                dcls[L] = d
        ranked = sorted(dcls.items(), key=lambda kv: kv[1])
        p = ranked[0][0]
        corr.append(int(p == yl)); pred.append(p); truth.append(yl)
        margin.append(ranked[1][1] - ranked[0][1] if len(ranked) > 1 else 0.0)
    return np.array(corr), pred, np.array(margin), truth


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = max(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k, n + 1)) * 0.5 ** n
    return min(p, 1.0)


def main():
    out = open(ROOT / "logs" / "research-exp20-20260705.log", "w", encoding="utf-8", buffering=1)
    def log(*a): print(*a); print(*a, file=out)
    s = sessions_full(); train, test = load(s[-2]), load(s[-1])
    allF = np.vstack([e[1] for e in train]); muF, sdF = allF.mean(0), allF.std(0) + 1e-9
    allD = np.vstack([np.diff(e[1], axis=0, prepend=e[1][:1]) for e in train]); muD, sdD = allD.mean(0), allD.std(0) + 1e-9
    stats = (muF, sdF, muD, sdD)
    cB, pB, mB, truth = per_clip(train, test, "BW", stats)
    cM, pM, mM, _ = per_clip(train, test, "MFCC", stats)
    n = len(truth)
    log(f"EXP-20 COMPLEMENTARITY  train={s[-2]} test={s[-1]}  n={n}\n")

    n11 = int(np.sum((cB == 1) & (cM == 1)))     # both right
    n00 = int(np.sum((cB == 0) & (cM == 0)))     # both wrong (double-fault)
    n10 = int(np.sum((cB == 1) & (cM == 0)))     # BW only
    n01 = int(np.sum((cB == 0) & (cM == 1)))     # MFCC only
    log("  A) contingency (BW × MFCC):")
    log(f"     both-right {n11}  BW-only {n10}  MFCC-only {n01}  both-wrong {n00}")
    log(f"     BW acc {cB.mean()*100:.1f}%  MFCC acc {cM.mean()*100:.1f}%")
    log(f"     McNemar exact p (BW vs MFCC, on {n10}/{n01} discordant) = {mcnemar_exact(n10, n01):.3f}"
        f"  -> {'DIFFER' if mcnemar_exact(n10, n01) < 0.05 else 'NO significant difference (TIE)'}\n")

    # B) ensemble metrics
    disagree = int(np.sum(np.array(pB) != np.array(pM)))
    Q_num = n11 * n00 - n10 * n01; Q_den = n11 * n00 + n10 * n01
    Q = Q_num / Q_den if Q_den else float("nan")
    oracle = (n11 + n10 + n01) / n
    log("  B) ensemble metrics:")
    log(f"     disagreement rate = {disagree}/{n} = {disagree/n*100:.0f}%")
    log(f"     double-fault (both wrong) = {n00}/{n} = {n00/n*100:.0f}%")
    log(f"     Q-statistic = {Q:.3f}  (0=independent errors, 1=identical errors; lower=more complementary)")
    log(f"     ORACLE ceiling (>=1 correct) = {oracle*100:.1f}%  <- max any fusion could reach\n")

    # C) fusion plausibility: on disagreements, pick the higher z-margin system
    zB = (mB - mB.mean()) / (mB.std() + 1e-9)
    zM = (mM - mM.mean()) / (mM.std() + 1e-9)
    dis_idx = [i for i in range(n) if pB[i] != pM[i]]
    conf_right = sum((zB[i] >= zM[i] and cB[i]) or (zB[i] < zM[i] and cM[i]) for i in dis_idx)
    log("  C) fusion plausibility (confidence-pick, NOT a trained hybrid):")
    log(f"     on {len(dis_idx)} disagreement clips, higher-z-margin system is correct {conf_right}/{len(dis_idx)}"
        f" ({conf_right/max(1,len(dis_idx))*100:.0f}%)  (>50% => confidence-fusion is plausible)")
    # full confidence-pick ensemble accuracy
    ens = 0
    for i in range(n):
        pick_correct = cB[i] if zB[i] >= zM[i] else cM[i]
        ens += pick_correct
    log(f"     confidence-pick ensemble accuracy = {ens/n*100:.1f}%  (vs BW {cB.mean()*100:.1f}%, MFCC {cM.mean()*100:.1f}%,"
        f" oracle {oracle*100:.1f}%)")
    log("\n  Read: low Q + low double-fault + high oracle => real ensemble headroom; confidence-pick >singles")
    log("  => a simple confidence fusion is worth building. n=1 speaker, 2 sessions. DONE")
    out.close()


if __name__ == "__main__":
    main()
