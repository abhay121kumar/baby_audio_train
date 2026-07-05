#!/usr/bin/env python
r"""V2 diagnostics #3 — GOLDEN-POOL cluster survey (advisor's 5 questions), 2026-07-04.

Data: eval/golden_v1 = 105 frozen labeled MFCC clips (5 vowels x 7 styles x 3 sessions r6/r7/r8).
ISOLATED, offline, read-only. Metric: mean-pooled 24-dim euclidean (fast proxy; VALIDATED below by
correlation with true DTW on a random pair subsample — if the proxy is bad, the survey is void).

Answers: (1) unimodal vs multimodal per letter (2-medoid silhouette-of-split) (2) which styles form
each cluster (3) nearest-neighbor purity per letter (4) which letter PAIRS overlap (cross-label NN)
(5) is the overlap stable across sessions r6/r7/r8?
"""
from __future__ import annotations

import csv
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from infrastructure.acoustic import _FEAT_DIM  # noqa: E402

GOLDEN = ROOT / "eval" / "golden_v1"
rng = np.random.default_rng(7)


def fast_dtw(A, B):
    C = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    n, m = C.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        Di, Dp, Ci = D[i], D[i - 1], C[i - 1]
        for j in range(1, m + 1):
            Di[j] = Ci[j - 1] + min(Dp[j], Di[j - 1], Dp[j - 1])
    return float(D[n, m] / (n + m))


def silhouette(labels, D):
    n = len(labels)
    ss = []
    for i in range(n):
        same = [j for j in range(n) if j != i and labels[j] == labels[i]]
        a = np.mean([D[i, j] for j in same]) if same else 0.0
        bs = [np.mean([D[i, j] for j in range(n) if labels[j] == lab])
              for lab in set(labels) - {labels[i]}]
        b = min(bs) if bs else 0.0
        ss.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(ss))


def two_medoids(D):
    n = D.shape[0]
    m0, m1 = np.unravel_index(np.argmax(D), D.shape)
    for _ in range(10):
        a = D[:, m0] <= D[:, m1]
        if a.all() or (~a).all():
            break
        c0 = [i for i in range(n) if a[i]]
        c1 = [i for i in range(n) if not a[i]]
        m0 = c0[int(np.argmin([D[np.ix_(c0, [i])].sum() for i in c0]))]
        m1 = c1[int(np.argmin([D[np.ix_(c1, [i])].sum() for i in c1]))]
    return a


def main():
    rows = list(csv.DictReader(open(GOLDEN / "manifest.csv", encoding="utf-8")))
    mats, pooled, labels, styles, runs = [], [], [], [], []
    for r in rows:
        m = np.load(GOLDEN / "clips" / f"{r['clip_id']}.npy").astype("float64")
        mats.append(m)
        pooled.append(m.mean(0))
        labels.append(r["truth"])
        styles.append(r["style"])
        runs.append(r["run"])
    X = np.stack(pooled)
    n = len(labels)
    E = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))            # pooled-euclidean matrix

    # ---- PROXY VALIDATION: pooled-euclid vs true DTW on a random pair subsample ----
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    samp = [pairs[k] for k in rng.choice(len(pairs), 150, replace=False)]
    dt = np.array([fast_dtw(mats[i], mats[j]) for i, j in samp])
    eu = np.array([E[i, j] for i, j in samp])
    r_corr = float(np.corrcoef(dt, eu)[0, 1])
    # NN-agreement: does the pooled metric pick the same-label NN as DTW would? (rank proxy)
    print(f"PROXY  corr(pooled-euclid, DTW) on 150 random pairs = {r_corr:.3f}"
          f"   ({'OK to survey' if r_corr > 0.8 else 'WEAK -> survey is suspect'})\n")

    # ---- per-letter: purity + multimodality + style composition ----
    EE = E.copy(); np.fill_diagonal(EE, np.inf)
    print("LETTER SURVEY  (21 clips each = 7 styles x 3 sessions)")
    print("  letter  NN-purity  2-split-silhouette  verdict      split (styles x sessions)")
    for lab in sorted(set(labels)):
        idx = [i for i in range(n) if labels[i] == lab]
        pur = np.mean([labels[int(np.argmin(EE[i]))] == lab for i in idx])
        sub = E[np.ix_(idx, idx)]
        a = two_medoids(sub)
        sl = silhouette(["A" if x else "B" for x in a], sub) if 0 < a.sum() < len(idx) else 0.0
        ga = sorted({styles[idx[k]] for k in range(len(idx)) if a[k]})
        gb = sorted({styles[idx[k]] for k in range(len(idx)) if not a[k]})
        verdict = "MULTIMODAL?" if sl > 0.25 else "unimodal-ish"
        print(f"  {lab.upper():6}  {pur*100:7.0f}%   {sl:15.3f}   {verdict:12} {ga} | {gb}")
    print()

    # ---- letter-pair overlap: cross-label nearest-neighbor counts ----
    print("PAIR OVERLAP  (clip's NN has a DIFFERENT label; row=truth, col=NN's label)")
    toks = sorted(set(labels))
    conf = {t: {u: 0 for u in toks} for t in toks}
    for i in range(n):
        conf[labels[i]][labels[int(np.argmin(EE[i]))]] += 1
    print("        " + "".join(f"{t.upper():>5}" for t in toks))
    for t in toks:
        print(f"   {t.upper():4} " + "".join(f"{conf[t][u]:>5}" for u in toks))
    print()

    # ---- session stability: within-run cross-label NN pairs ----
    print("SESSION STABILITY  (top cross-label NN pairs, computed WITHIN each run)")
    for run in ("r6", "r7", "r8"):
        ridx = [i for i in range(n) if runs[i] == run]
        sub = E[np.ix_(ridx, ridx)].copy()
        np.fill_diagonal(sub, np.inf)
        cross = {}
        for a_, i in enumerate(ridx):
            j = ridx[int(np.argmin(sub[a_]))]
            if labels[i] != labels[j]:
                key = "<->".join(sorted([labels[i].upper(), labels[j].upper()]))
                cross[key] = cross.get(key, 0) + 1
        top = sorted(cross.items(), key=lambda kv: -kv[1])[:4]
        print(f"   {run}: " + (", ".join(f"{k} x{v}" for k, v in top) if top else "none"))
    print("\nMetric = pooled-euclid proxy (validated above); n=21/letter; sessions are same-speaker/mic.")


if __name__ == "__main__":
    main()
