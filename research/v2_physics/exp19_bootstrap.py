#!/usr/bin/env python
r"""V2-physics EXP-19 — is 81.6% real or a 6-clip fluke? paired BOOTSTRAP + per-clip/per-letter attribution
(isolated; CHARTER.md). 2026-07-05. Advisor: "which six clips? bootstrap the improvement; don't claim
victory on a single 49-clip split."

Reuses exp18's CLEAN pipeline (PLAIN / BW / MFCC), computes per-clip correctness (deterministic), then:
  A) paired bootstrap (1000 resamples of the 49 test clips, with replacement) -> 95% CI for BW-PLAIN and
     BW-MFCC. If a CI excludes 0, that comparison is credible; if it straddles 0, it's a fluke.
  B) per-letter correct counts + WHICH clips BW fixes over PLAIN and where BW vs MFCC disagree.
Reads ONLY eval/v2_raw + frozen READ-ONLY. FAST FOREGROUND (E: only)."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research" / "v2_physics"))

import numpy as np  # noqa: E402

from exp18_clean import LETTERS, build, dtw, load, sessions_full  # noqa: E402 -- reuse the clean pipeline

rng = np.random.default_rng(20260705)


def per_clip(train, test, kind, stats):
    tr = [(e[0], build(e, kind, *stats)) for e in train]
    correct, pred, truth = [], [], []
    for e in test:
        yl = e[0]; q = build(e, kind, *stats)
        dcls = {}
        for L, r in tr:
            d = dtw(q, r)
            if d < dcls.get(L, np.inf):
                dcls[L] = d
        p = min(dcls, key=dcls.get)
        correct.append(int(p == yl)); pred.append(p); truth.append(yl)
    return np.array(correct), pred, truth


def main():
    out = open(ROOT / "logs" / "research-exp19-20260705.log", "w", encoding="utf-8", buffering=1)
    def log(*a): print(*a); print(*a, file=out)
    s = sessions_full(); train, test = load(s[-2]), load(s[-1])
    allF = np.vstack([e[1] for e in train]); muF, sdF = allF.mean(0), allF.std(0) + 1e-9
    allD = np.vstack([np.diff(e[1], axis=0, prepend=e[1][:1]) for e in train]); muD, sdD = allD.mean(0), allD.std(0) + 1e-9
    stats = (muF, sdF, muD, sdD)

    C = {}
    truth = None
    for k in ("PLAIN", "BW", "MFCC"):
        C[k], pred, truth = per_clip(train, test, k, stats)
    n = len(truth)
    log(f"EXP-19 BOOTSTRAP  train={s[-2]} test={s[-1]}  n={n} test clips\n")
    log("  point accuracy: " + "  ".join(f"{k} {C[k].mean()*100:.1f}% ({C[k].sum()}/{n})" for k in C) + "\n")

    # A) paired bootstrap
    B = 2000
    accs = {k: [] for k in C}
    dbp, dbm = [], []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        for k in C:
            accs[k].append(C[k][idx].mean())
        dbp.append(C["BW"][idx].mean() - C["PLAIN"][idx].mean())
        dbm.append(C["BW"][idx].mean() - C["MFCC"][idx].mean())
    def ci(x): return (np.percentile(x, 2.5) * 100, np.percentile(x, 97.5) * 100)
    log("  A) paired bootstrap (2000 resamples), 95% CI:")
    for k in C:
        lo, hi = ci(accs[k]); log(f"     {k:6} acc 95%CI = [{lo:.1f}, {hi:.1f}]%")
    lo, hi = ci(dbp); frac = np.mean(np.array(dbp) > 0)
    log(f"     BW - PLAIN : mean {np.mean(dbp)*100:+.1f}pts  95%CI [{lo:+.1f}, {hi:+.1f}]  P(>0)={frac:.3f}"
        f"  -> {'CREDIBLE' if lo > 0 else 'straddles 0'}")
    lo, hi = ci(dbm); frac = np.mean(np.array(dbm) > 0)
    log(f"     BW - MFCC  : mean {np.mean(dbm)*100:+.1f}pts  95%CI [{lo:+.1f}, {hi:+.1f}]  P(>0)={frac:.3f}"
        f"  -> {'CREDIBLE' if lo > 0 else 'straddles 0 (NOT significant)'}")

    # B) per-letter + which clips flip
    log("\n  B) per-letter correct (of 7):")
    log("     letter  PLAIN  BW  MFCC")
    for L in LETTERS:
        m = [i for i in range(n) if truth[i] == L]
        log(f"     {L:6}   {sum(C['PLAIN'][m])}/{len(m)}   {sum(C['BW'][m])}/{len(m)}  {sum(C['MFCC'][m])}/{len(m)}")
    fixed = [(truth[i]) for i in range(n) if C["BW"][i] and not C["PLAIN"][i]]
    broke = [(truth[i]) for i in range(n) if not C["BW"][i] and C["PLAIN"][i]]
    import collections
    log(f"\n  BW fixes over PLAIN: {dict(collections.Counter(fixed))}   (net +{len(fixed)-len(broke)})")
    log(f"  BW breaks vs PLAIN: {dict(collections.Counter(broke))}")
    bw_only = [truth[i] for i in range(n) if C["BW"][i] and not C["MFCC"][i]]
    mfcc_only = [truth[i] for i in range(n) if C["MFCC"][i] and not C["BW"][i]]
    log(f"  BW-right/MFCC-wrong: {dict(collections.Counter(bw_only))}   MFCC-right/BW-wrong: {dict(collections.Counter(mfcc_only))}")
    log("\n  Verdict logic: BW-PLAIN CI>0 = bandwidth weighting real; BW-MFCC CI straddling 0 = 'beats MFCC'")
    log("  is NOT established (as advisor suspected). n=1 speaker, 2 sessions. DONE")
    out.close()


if __name__ == "__main__":
    main()
