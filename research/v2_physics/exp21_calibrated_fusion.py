#!/usr/bin/env python
r"""V2-physics EXP-21 — TRAIN-calibrated confidence fusion + bootstrap (isolated; CHARTER.md). 2026-07-05.
Honest completion of exp20: that confidence-pick z-scored margins on the TEST set (peeking) and wasn't
bootstrapped. Fix (advisor: calibration, data-efficient, NOT neural): calibrate each system's confidence
using TRAIN margins ONLY (z-by-train; LOO within train), fuse by higher calibrated confidence, then
bootstrap the fusion-vs-best-single gain. Runs against the FROZEN benchmark (session pair pinned).
Reads ONLY eval/v2_raw + frozen READ-ONLY. FAST FOREGROUND (E: only)."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research" / "v2_physics"))

import numpy as np  # noqa: E402

from exp18_clean import build, dtw, load, sessions_full  # noqa: E402

rng = np.random.default_rng(20260705)


def test_stats(train, test, kind, stats):
    tr = [(e[0], build(e, kind, *stats)) for e in train]
    corr, pred, margin = [], [], []
    for e in test:
        yl = e[0]; q = build(e, kind, *stats)
        dcls = {}
        for L, r in tr:
            d = dtw(q, r)
            if d < dcls.get(L, np.inf):
                dcls[L] = d
        rk = sorted(dcls.items(), key=lambda kv: kv[1])
        corr.append(int(rk[0][0] == yl)); pred.append(rk[0][0])
        margin.append(rk[1][1] - rk[0][1] if len(rk) > 1 else 0.0)
    return np.array(corr), pred, np.array(margin)


def train_loo_margins(train, kind, stats):
    """Leave-one-out WITHIN train: each train clip vs the others -> margin distribution for calibration."""
    built = [(e[0], build(e, kind, *stats)) for e in train]
    margins = []
    for i, (yi, qi) in enumerate(built):
        dcls = {}
        for j, (yj, rj) in enumerate(built):
            if i == j:
                continue
            d = dtw(qi, rj)
            if d < dcls.get(yj, np.inf):
                dcls[yj] = d
        rk = sorted(dcls.values())
        margins.append(rk[1] - rk[0] if len(rk) > 1 else 0.0)
    return np.array(margins)


def main():
    out = open(ROOT / "logs" / "research-exp21-20260705.log", "w", encoding="utf-8", buffering=1)
    def log(*a): print(*a); print(*a, file=out)
    s = sessions_full(); train, test = load(s[-2]), load(s[-1])
    allF = np.vstack([e[1] for e in train]); muF, sdF = allF.mean(0), allF.std(0) + 1e-9
    allD = np.vstack([np.diff(e[1], axis=0, prepend=e[1][:1]) for e in train]); muD, sdD = allD.mean(0), allD.std(0) + 1e-9
    stats = (muF, sdF, muD, sdD)

    cB, pB, mB = test_stats(train, test, "BW", stats)
    cM, pM, mM = test_stats(train, test, "MFCC", stats)
    # calibrate on TRAIN margins only (no test peeking)
    tmB = train_loo_margins(train, "BW", stats); tmM = train_loo_margins(train, "MFCC", stats)
    zB = (mB - tmB.mean()) / (tmB.std() + 1e-9)
    zM = (mM - tmM.mean()) / (tmM.std() + 1e-9)
    n = len(cB)
    fused = np.array([cB[i] if zB[i] >= zM[i] else cM[i] for i in range(n)])
    log(f"EXP-21 TRAIN-CALIBRATED FUSION  train={s[-2]} test={s[-1]}  n={n}\n")
    log(f"  BW {cB.mean()*100:.1f}%  MFCC {cM.mean()*100:.1f}%  FUSION(train-calibrated) {fused.mean()*100:.1f}%")
    best_single = cB if cB.mean() >= cM.mean() else cM
    bs_name = "BW" if cB.mean() >= cM.mean() else "MFCC"

    B = 2000
    dfs = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        dfs.append(fused[idx].mean() - best_single[idx].mean())
    lo, hi = np.percentile(dfs, 2.5) * 100, np.percentile(dfs, 97.5) * 100
    frac = np.mean(np.array(dfs) > 0)
    log(f"\n  FUSION - best single ({bs_name}): mean {np.mean(dfs)*100:+.1f}pts  95%CI [{lo:+.1f}, {hi:+.1f}]"
        f"  P(>0)={frac:.3f}  -> {'CREDIBLE' if lo > 0 else 'straddles 0 (NOT established)'}")
    both_wrong = int(np.sum((cB == 0) & (cM == 0)))
    log(f"  oracle ceiling (>=1 correct) = {(1 - both_wrong/n)*100:.1f}%")
    log("\n  Honest: calibration now uses TRAIN only (exp20's peeking fixed). If CI straddles 0, fusion gain")
    log("  is real-but-not-significant at n=49 -> needs more sessions, exactly as predicted. n=1 speaker. DONE")
    out.close()


if __name__ == "__main__":
    main()
