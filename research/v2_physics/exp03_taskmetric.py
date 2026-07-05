#!/usr/bin/env python
r"""V2-physics EXP-03 — CONFOUND-IMMUNE task metric at MATCHED dimensionality (isolated; CHARTER.md).

EXP-02 showed the invariance RATIO is dimensionality-confounded (MFCC-2d 'wins'). So drop the ratio and
use a TASK metric that compression cannot game: leave-one-out 1-NN letter classification (7 letters,
chance 1/7=14%). Compare at MATCHED 5 dims: MFCC-PCA-5d vs FORMANT-5d. Also full MFCC-24d for reference.
Reads ONLY eval/v2_raw + frozen primitives READ-ONLY. Writes logs/research-exp03-<one>.log (E:).
CAVEAT: single session -> within-session LOO has rendition leakage (inflates BOTH equally); the COMPARISON
is the result. A clean cross-session multi-letter test needs a 2nd full-letter capture (data dependency)."""
from __future__ import annotations

import pathlib
import sys
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from enroll_letters import SR, _analyze  # noqa: E402
from core.dto import UtteranceDTO  # noqa: E402
from infrastructure.acoustic import MfccDtwMatcher, _FEAT_DIM  # noqa: E402

OUT = open(ROOT / "logs" / "research-exp03-20260705.log", "w", encoding="utf-8", buffering=1)


def log(*a):
    print(*a); print(*a, file=OUT)


matcher = MfccDtwMatcher(use_cmn=False)
SESSION, LETTERS = "20260704-105511", ["a", "e", "i", "o", "u", "w", "y"]
NFFT, HOP, LPC_ORDER = 400, 160, 16


def levinson(r, order):
    a = np.zeros(order + 1); a[0] = 1.0; e = r[0]
    if e <= 0:
        return a
    for i in range(1, order + 1):
        acc = r[i] + sum(a[j] * r[i - j] for j in range(1, i))
        k = -acc / e; a[1:i] = a[1:i] + k * a[1:i][::-1]; a[i] = k; e *= (1 - k * k)
        if e <= 0:
            break
    return a


def formants(seg):
    sig = np.asarray(seg, np.float64)
    if sig.size < NFFT:
        sig = np.pad(sig, (0, NFFT - sig.size))
    n = 1 + (len(sig) - NFFT) // HOP
    F1, F2, F3 = [], [], []
    for i in range(n):
        w = sig[i * HOP:i * HOP + NFFT] * np.hamming(NFFT)
        w = np.append(w[0], w[1:] - 0.97 * w[:-1])
        r = np.array([float(np.dot(w[:NFFT - lag], w[lag:])) for lag in range(LPC_ORDER + 1)])  # fast autocorr
        if r[0] == 0:
            continue
        fs = sorted(np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi)
                    for z in np.roots(levinson(r, LPC_ORDER)) if np.imag(z) > 0.01
                    and 90 < np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi) < 4000
                    and -0.5 * (SR / np.pi) * np.log(np.abs(z) + 1e-12) < 500)
        F1.append(fs[0] if fs else np.nan); F2.append(fs[1] if len(fs) > 1 else np.nan)
        F3.append(fs[2] if len(fs) > 2 else np.nan)
    F1, F2, F3 = np.array(F1), np.array(F2), np.array(F3)
    k = max(1, len(F2) // 3)
    def m(x): return float(np.nanmean(x)) if x.size and not np.all(np.isnan(x)) else 0.0
    o2 = m(F2[:k])
    return np.array([m(F1), m(F2), m(F3), o2, m(F2[k:2 * k]) - o2])


def mfcc_pool(seg):
    pcm = (np.asarray(seg, "float32") * 32768.0).astype("int16").tobytes()
    ms = int(len(seg) / SR * 1000)
    b = matcher.extract_features(UtteranceDTO(uuid.uuid4().hex, pcm, SR, 0, ms, ms))
    return np.frombuffer(b, "float32").reshape(-1, _FEAT_DIM).mean(0)


def load():
    d = {}
    for L in LETTERS:
        cs = []
        for p in sorted((ROOT / "eval" / "v2_raw" / L).glob(f"{L}_{SESSION}_*.npy")):
            seg, pk, du, wy = _analyze(np.load(p))
            if seg is not None:
                cs.append(np.asarray(seg, np.float64))
        d[L] = cs
    return d


def to_matrix(feats):
    keys, X, y = [], [], []
    for L, vs in feats.items():
        for i, v in enumerate(vs):
            keys.append((L, i)); X.append(v); y.append(L)
    return np.vstack(X).astype(np.float64), y


def loo_1nn(X, y, k=None):
    # optional PCA to k dims (fit on the LOO-training rows only -> no leakage), z-score, 1-NN
    n = len(y); correct = 0
    for t in range(n):
        tr = [i for i in range(n) if i != t]
        Xtr = X[tr]; ytr = [y[i] for i in tr]; xte = X[t]
        mu = Xtr.mean(0); Xtr_c = Xtr - mu; xte_c = xte - mu
        if k is not None and k < X.shape[1]:
            U, S, Vt = np.linalg.svd(Xtr_c, full_matrices=False)
            P = Vt[:k].T
            Xtr_c = Xtr_c @ P; xte_c = xte_c @ P
        sd = Xtr_c.std(0) + 1e-9
        Xtr_z = Xtr_c / sd; xte_z = xte_c / sd
        d = np.sqrt(((Xtr_z - xte_z) ** 2).sum(1))
        correct += (ytr[int(np.argmin(d))] == y[t])
    return correct / n


def main():
    data = load()
    Xm, ym = to_matrix({L: [mfcc_pool(s) for s in cs] for L, cs in data.items()})
    Xf, yf = to_matrix({L: [formants(s) for s in cs] for L, cs in data.items()})
    log("LOO 1-NN 7-letter classification (chance = 14.3%); PCA fit on training rows only (no leakage):\n")
    log(f"  MFCC 24d (full)        {loo_1nn(Xm, ym)*100:.1f}%")
    log(f"  MFCC 5d (PCA)          {loo_1nn(Xm, ym, k=5)*100:.1f}%")
    log(f"  FORMANT 5d (physics)   {loo_1nn(Xf, yf)*100:.1f}%")
    log("\nConfound-immune (task metric, matched 5d). PREDICTION: FORMANT-5d >= MFCC-5d.")
    log("CAVEAT: single-session within LOO -> rendition leakage inflates BOTH; comparison is the result;")
    log("clean cross-session multi-letter test needs a 2nd full-letter capture. DONE")


if __name__ == "__main__":
    main()
