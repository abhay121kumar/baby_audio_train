#!/usr/bin/env python
r"""V2-physics EXP-15 — ESTIMATOR quality, not new features (isolated; CHARTER.md). 2026-07-05.

Advisor-A reframe: the noise is in x(t)->(F1,F2,F3); every representation inherits it. So hold the
representation FIXED (formant-5) and vary ONLY how the formant mean is ESTIMATED. This is a WITHIN-speaker
question (north-star = cross-session, same speaker) -> NOT a cross-speaker proxy -> consistent with the
'proxy well is dry' call. Estimators of the F1/F2/F3 mean (onset/slope held identical):
  UNIFORM  w=1                 (== original formant-5, sanity ~65.3%)
  ENERGY   w=E_i              (== current champion EW, ~69.4%)
  BW       w=1/B_i            (sharp resonance = low bandwidth = high confidence)
  INVVAR   w=E_i/B_i^2        (energy x sharpness^2 = combined inverse-variance)
  E/B      w=E_i/B_i          (energy x sharpness)
Also: on the best estimator, Euclidean vs DIAGONAL-Mahalanobis (per-feature 1/var; no full covariance).
Reads ONLY eval/v2_raw + frozen READ-ONLY. FAST FOREGROUND (E: only)."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research" / "v2_physics"))

import numpy as np  # noqa: E402

from enroll_letters import _analyze  # noqa: E402
from bench import LETTERS, _autocorr, _levinson  # noqa: E402

SR, NFFT, HOP = 16000, 400, 160


def track_fb(seg):
    """Per-frame F(3), B(3) [bandwidth], energy. NaN where a formant is missing."""
    sig = np.asarray(seg, np.float64)
    if sig.size < NFFT:
        sig = np.pad(sig, (0, NFFT - sig.size))
    F, B, E = [], [], []
    for i in range(1 + (len(sig) - NFFT) // HOP):
        fr = sig[i * HOP:i * HOP + NFFT]
        E.append(np.sqrt(np.mean(fr ** 2)))
        w = fr * np.hamming(NFFT); w = np.append(w[0], w[1:] - 0.97 * w[:-1])
        r = _autocorr(w, 16)
        if r[0] == 0:
            F.append([np.nan] * 3); B.append([np.nan] * 3); continue
        fb = sorted((np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi),
                     -0.5 * (SR / np.pi) * np.log(np.abs(z) + 1e-12))
                    for z in np.roots(_levinson(r, 16)) if np.imag(z) > 0.01)
        fb = [(f, bw) for f, bw in fb if 90 < f < 4000 and bw < 600]
        F.append([fb[k][0] if len(fb) > k else np.nan for k in range(3)])
        B.append([fb[k][1] if len(fb) > k else np.nan for k in range(3)])
    return np.array(F), np.array(B), np.array(E)


def wmean(col, w):
    m = ~np.isnan(col)
    return float(np.sum(w[m] * col[m]) / (np.sum(w[m]) + 1e-9)) if m.any() else 0.0


def formant5(seg, estimator):
    F, B, E = track_fb(seg)
    if estimator == "UNIFORM":
        W = [np.ones(len(E))] * 3
    elif estimator == "ENERGY":
        W = [E] * 3
    elif estimator == "BW":
        W = [1.0 / (B[:, d] + 1e-6) for d in range(3)]
    elif estimator == "INVVAR":
        W = [E / (B[:, d] ** 2 + 1e-6) for d in range(3)]
    elif estimator == "E/B":
        W = [E / (B[:, d] + 1e-6) for d in range(3)]
    else:
        raise ValueError(estimator)
    means = [wmean(F[:, d], np.nan_to_num(W[d])) for d in range(3)]
    F2 = F[:, 1]; k = max(1, len(F2) // 3)                    # onset/slope: IDENTICAL across estimators
    def nm(x): return float(np.nanmean(x)) if np.any(~np.isnan(x)) else 0.0
    o2 = nm(F2[:k])
    return np.array([means[0], means[1], means[2], o2, nm(F2[k:2 * k]) - o2])


def sessions_full():
    per = {}
    for L in LETTERS:
        for p in (ROOT / "eval" / "v2_raw" / L).glob(f"{L}_*.npy"):
            per.setdefault(p.stem.split("_")[1], set()).add(L)
    return sorted(t for t, ls in per.items() if set(LETTERS) <= ls)


def collect(tag, est):
    d = {L: [] for L in LETTERS}
    for L in LETTERS:
        for p in sorted((ROOT / "eval" / "v2_raw" / L).glob(f"{L}_{tag}_*.npy")):
            seg, pk, du, wy = _analyze(np.load(p))
            if seg is not None:
                d[L].append(formant5(np.asarray(seg, np.float64), est))
    return d


def xy(d):
    X, y = [], []
    for L in LETTERS:
        for v in d[L]:
            X.append(v); y.append(L)
    return np.vstack(X), y


def euclid(Xtr, ytr, Xte, yte, diag_maha=False):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    if diag_maha:                                            # per-feature within-class variance weighting
        wv = np.zeros(A.shape[1])
        for L in LETTERS:
            Xi = A[[i for i, y in enumerate(ytr) if y == L]]
            wv += Xi.var(0) * len(Xi)
        wv = wv / len(ytr) + 1e-6
        A = A / np.sqrt(wv); B = B / np.sqrt(wv)
    return sum(ytr[int(np.argmin(np.sqrt(((A - q) ** 2).sum(1))))] == yl for q, yl in zip(B, yte)) / len(yte)


def main():
    out = open(ROOT / "logs" / "research-exp15-20260705.log", "w", encoding="utf-8", buffering=1)
    def log(*a): print(*a); print(*a, file=out)
    sess = sessions_full()
    log(f"EXP-15 ESTIMATOR QUALITY  train={sess[-2]} test={sess[-1]}  chance 14.3% (formant-5 fixed)\n")
    log("  A) estimator of the F1/F2/F3 mean (onset/slope identical), cross-session Euclidean 1-NN:")
    results = {}
    for est in ("UNIFORM", "ENERGY", "BW", "INVVAR", "E/B"):
        tr, te = collect(sess[-2], est), collect(sess[-1], est)
        Xtr, ytr = xy(tr); Xte, yte = xy(te)
        acc = euclid(Xtr, ytr, Xte, yte)
        results[est] = (acc, (Xtr, ytr, Xte, yte))
        log(f"     {est:8} = {acc*100:.1f}%")
    best = max(results, key=lambda e: results[e][0])
    log(f"\n  B) best estimator ({best}): Euclidean vs diagonal-Mahalanobis:")
    Xtr, ytr, Xte, yte = results[best][1]
    log(f"     Euclidean            = {euclid(Xtr, ytr, Xte, yte)*100:.1f}%")
    log(f"     diagonal-Mahalanobis = {euclid(Xtr, ytr, Xte, yte, diag_maha=True)*100:.1f}%")
    log("\n  UNIFORM should ~= 65.3% (orig formant-5), ENERGY ~= 69.4% (champion EW) as sanity.")
    log("  If BW/INVVAR > ENERGY: better ESTIMATION of the same quantity beats new features (advisor-A).")
    log("  If none beats ENERGY: estimator is NOT the bottleneck -> data wall confirmed. n=1 speaker. DONE")
    out.close()


if __name__ == "__main__":
    main()
