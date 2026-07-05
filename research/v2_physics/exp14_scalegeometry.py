#!/usr/bin/env python
r"""V2-physics EXP-14 — SCALE GEOMETRY: CLR + PCA-scale-separation + beta-curve + pooled-Mahalanobis
(isolated; CHARTER.md). 2026-07-05. Treats speaker-normalization as REMOVING a nuisance (global log-scale)
while keeping identity structure — the principled version of exp13's hand-picked ratios.

A) representations from energy-weighted (F1,F2,F3): ABS, LOGDIFF, CLR (centered-log-ratio), PCA-noPC1
   (drop the empirically-found scale axis). Report within-speaker + full beta-warp CURVE (not one number).
B) PC1-IS-SCALE check: cosine(PC1 of log-formants, [1,1,1]/sqrt3). If ~1, PCA auto-finds scale.
C) CLASSIFIER test: Euclidean 1-NN vs pooled-covariance Mahalanobis nearest-centroid (is 1-NN the wall?).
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


def ewF(seg):
    sig = np.asarray(seg, np.float64)
    if sig.size < NFFT:
        sig = np.pad(sig, (0, NFFT - sig.size))
    F, E = [], []
    for i in range(1 + (len(sig) - NFFT) // HOP):
        fr = sig[i * HOP:i * HOP + NFFT]
        E.append(np.sqrt(np.mean(fr ** 2)))
        w = fr * np.hamming(NFFT); w = np.append(w[0], w[1:] - 0.97 * w[:-1])
        r = _autocorr(w, 16)
        if r[0] == 0:
            F.append([np.nan] * 3); continue
        fb = sorted(f for f, bw in
                    ((np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi),
                      -0.5 * (SR / np.pi) * np.log(np.abs(z) + 1e-12))
                     for z in np.roots(_levinson(r, 16)) if np.imag(z) > 0.01)
                    if 90 < f < 4000 and bw < 600)
        F.append([fb[0] if len(fb) > 0 else np.nan, fb[1] if len(fb) > 1 else np.nan,
                  fb[2] if len(fb) > 2 else np.nan])
    F = np.array(F); E = np.array(E); w = E / (E.sum() + 1e-9)
    out = []
    for d in range(3):
        col = F[:, d]; m = ~np.isnan(col)
        out.append(float(np.sum(w[m] * col[m]) / (np.sum(w[m]) + 1e-9)) if m.any() else 300.0 * (d + 1))
    return np.maximum(np.array(out), 1e-6)


def warp(seg, beta):
    n = len(seg); m = max(8, int(n * beta))
    return np.interp(np.linspace(0, n - 1, m), np.arange(n), seg)


def sessions_full():
    per = {}
    for L in LETTERS:
        for p in (ROOT / "eval" / "v2_raw" / L).glob(f"{L}_*.npy"):
            per.setdefault(p.stem.split("_")[1], set()).add(L)
    return sorted(t for t, ls in per.items() if set(LETTERS) <= ls)


def collectF(tag, beta=None):
    d = {L: [] for L in LETTERS}
    for L in LETTERS:
        for p in sorted((ROOT / "eval" / "v2_raw" / L).glob(f"{L}_{tag}_*.npy")):
            seg, pk, du, wy = _analyze(np.load(p))
            if seg is None:
                continue
            s = np.asarray(seg, np.float64)
            if beta is not None:
                s = warp(s, beta)
            d[L].append(ewF(s))
    return d


# representation transforms on a raw [F1,F2,F3]
def rep(F, kind, pca=None):
    lF = np.log(F)
    if kind == "ABS":
        return F
    if kind == "LOGDIFF":
        return np.array([lF[1] - lF[0], lF[2] - lF[1]])
    if kind == "CLR":
        return lF - lF.mean()
    if kind == "PCA-noPC1":
        return (lF - pca["mu"]) @ pca["V"][1:].T          # drop PC1 (scale axis)
    raise ValueError(kind)


def mats(dF, kind, pca=None):
    X, y = [], []
    for L in LETTERS:
        for F in dF[L]:
            X.append(rep(F, kind, pca)); y.append(L)
    return np.vstack(X), y


def euclid_1nn(Xtr, ytr, Xte, yte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    return sum(ytr[int(np.argmin(np.sqrt(((A - q) ** 2).sum(1))))] == yl for q, yl in zip(B, yte)) / len(yte)


def maha_centroid(Xtr, ytr, Xte, yte):
    """Pooled within-class covariance (LDA-style) nearest-centroid Mahalanobis."""
    d = Xtr.shape[1]
    Sw = np.zeros((d, d)); mus = {}
    for L in LETTERS:
        Xi = Xtr[[i for i, y in enumerate(ytr) if y == L]]
        mus[L] = Xi.mean(0); Sw += np.cov(Xi.T, bias=True) * len(Xi)
    Sw = Sw / len(ytr) + 1e-3 * np.eye(d)                  # regularize
    Si = np.linalg.pinv(Sw)
    ok = 0
    for q, yl in zip(Xte, yte):
        best = min(LETTERS, key=lambda L: float((q - mus[L]) @ Si @ (q - mus[L])))
        ok += (best == yl)
    return ok / len(yte)


def main():
    out = open(ROOT / "logs" / "research-exp14-20260705.log", "w", encoding="utf-8", buffering=1)
    def log(*a): print(*a); print(*a, file=out)
    sess = sessions_full()
    trF = collectF(sess[-2]); teF = collectF(sess[-1])
    # fit PCA on TRAIN log-formants
    allT = np.vstack([np.log(F) for L in LETTERS for F in trF[L]])
    mu = allT.mean(0); U, S, Vt = np.linalg.svd(allT - mu, full_matrices=False)
    pca = {"mu": mu, "V": Vt}
    log(f"EXP-14 SCALE GEOMETRY  train={sess[-2]} test={sess[-1]}  chance 14.3%\n")

    # B) PC1-is-scale
    cos = abs(float(Vt[0] @ (np.ones(3) / np.sqrt(3))))
    log(f"B) PC1 of log-formants vs uniform-scale axis [1,1,1]/sqrt3:  cos = {cos:.3f}  "
        f"({'PC1 IS the scale axis' if cos > 0.9 else 'PC1 is NOT pure scale'})")
    log(f"   singular values (scale of each PC): {np.round(S, 2)}\n")

    # A) within-speaker + beta curve
    betas = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
    warpedF = {b: collectF(sess[-1], beta=b) for b in betas}
    log("A) accuracy vs VTL-warp beta (1.0 = unwarped/within-speaker):")
    log("   rep         " + " ".join(f"{b:>5}" for b in betas))
    for kind in ("ABS", "LOGDIFF", "CLR", "PCA-noPC1"):
        Xtr, ytr = mats(trF, kind, pca)
        row = []
        for b in betas:
            Xte, yte = mats(warpedF[b], kind, pca)
            row.append(euclid_1nn(Xtr, ytr, Xte, yte))
        flat = max(row) - min(row)
        log(f"   {kind:11} " + " ".join(f"{a*100:4.0f}%" for a in row) + f"   spread={flat*100:.0f}pts")
    log("   (flatter curve = more scale-invariant. beta!=1.0 columns = cross-'speaker' proxy.)\n")

    # C) classifier: Euclidean 1-NN vs pooled Mahalanobis, on CLR (within-speaker)
    log("C) classifier test (CLR rep, within-speaker beta=1.0):")
    Xtr, ytr = mats(trF, "CLR", pca); Xte, yte = mats(teF, "CLR", pca)
    log(f"   Euclidean 1-NN        = {euclid_1nn(Xtr, ytr, Xte, yte)*100:.1f}%")
    log(f"   pooled-Mahalanobis    = {maha_centroid(Xtr, ytr, Xte, yte)*100:.1f}%")
    log("   (if Mahalanobis >> 1-NN, the CLASSIFIER was the bottleneck, not the representation.)")
    log("\n  n=1 speaker, warp=resample PROXY (advisor-1: not a true speaker op). Real verdict = speaker#2. DONE")
    out.close()


if __name__ == "__main__":
    main()
