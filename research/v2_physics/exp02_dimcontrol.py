#!/usr/bin/env python
r"""V2-physics EXP-02 — dimensionality control for EXP-01 (isolated; see CHARTER.md).

Confound: EXP-01 compared MFCC-24d vs FORMANT-5d; high-dim distances concentrate. Fair test = reduce
MFCC to 5d (unsupervised PCA -> no label leakage) and re-run the invariance ratio. Also MFCC-2d/10d for
the curve. PREDICTION: FORMANT-5d still > MFCC-5d. Reads ONLY eval/v2_raw + frozen primitives READ-ONLY.
Writes logs/research-exp02-<one>.log (E:)."""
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

OUT = open(ROOT / "logs" / "research-exp02-20260705.log", "w", encoding="utf-8", buffering=1)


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
        r = np.correlate(w, w, "full")[NFFT - 1:NFFT - 1 + LPC_ORDER + 1]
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


def ratio_of(feats):
    allv = np.vstack([v for vs in feats.values() for v in vs])
    mu, sd = allv.mean(0), allv.std(0) + 1e-9
    Z = {L: [(v - mu) / sd for v in vs] for L, vs in feats.items()}
    wi = [np.linalg.norm(vs[i] - vs[j]) for vs in Z.values()
          for i in range(len(vs)) for j in range(i + 1, len(vs))]
    Ls = list(Z)
    be = [np.linalg.norm(u - v) for a in range(len(Ls)) for b in range(a + 1, len(Ls))
          for u in Z[Ls[a]] for v in Z[Ls[b]]]
    return float(np.mean(be)) / float(np.mean(wi))


def pca_reduce(feats, k):
    keys = [(L, i) for L, vs in feats.items() for i in range(len(vs))]
    X = np.vstack([feats[L][i] for L, i in keys]).astype(np.float64)
    Xc = X - X.mean(0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    P = Xc @ Vt[:k].T
    out = {L: [] for L in feats}
    for (L, i), row in zip(keys, P):
        out[L].append(row)
    var = float((S[:k] ** 2).sum() / (S ** 2).sum())
    return out, var


def main():
    data = load()
    mf = {L: [mfcc_pool(s) for s in cs] for L, cs in data.items()}
    fo = {L: [formants(s) for s in cs] for L, cs in data.items()}
    log("INVARIANCE RATIO (between/within; higher = better), dimensionality-controlled:\n")
    log(f"  MFCC 24d (full)          ratio = {ratio_of(mf):.3f}")
    for k in (10, 5, 2):
        red, var = pca_reduce(mf, k)
        log(f"  MFCC {k}d (PCA, {var*100:.0f}% var)   ratio = {ratio_of(red):.3f}")
    log(f"  FORMANT 5d (physics)     ratio = {ratio_of(fo):.3f}")
    log("\nPREDICTION: FORMANT-5d > MFCC-5d. If MFCC-5d catches up, the EXP-01 win was dimensionality.")
    log("n=49, 1 speaker -> DIRECTIONAL. DONE")


if __name__ == "__main__":
    main()
