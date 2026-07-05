#!/usr/bin/env python
r"""V2 REPRESENTATION-DISCOVERY BENCH (isolated; see CHARTER.md). 2026-07-05.

Framing (user+advisor): V2 is NOT "build a formant recognizer" — it is a FRAMEWORK that lets any
representation compete on the SAME confound-controlled evaluators. Formants are only challenger #1;
whichever representation survives objective testing is the one that ships.

    PCM (eval/v2_raw) --> REPRESENTATION fn (raw->vector) --> EVALUATORS
    representations: MFCC (baseline), FORMANT (challenger #1), + future (LPC, cochlear, scattering, nn)
    evaluators (all confound-immune / matched-dim aware):
      - accuracy : LOO 1-NN 7-letter classification (chance 14%); task metric compression can't game
      - stability: how little a letter's vector MOVES under nuisance variation (rendition spread),
                   z-scored per representation so it's scale-free (advisor's "representation stability")

Reads ONLY eval/v2_raw + frozen primitives READ-ONLY. Writes nothing production. FAST + FOREGROUND only
(no Monitor/background/C: — Rule 1). Run: ./.venv/Scripts/python.exe research/v2_physics/bench.py"""
from __future__ import annotations

import pathlib
import sys
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from enroll_letters import SR, _analyze  # noqa: E402 -- frozen, READ-ONLY
from core.dto import UtteranceDTO  # noqa: E402
from infrastructure.acoustic import MfccDtwMatcher, _FEAT_DIM  # noqa: E402

matcher = MfccDtwMatcher(use_cmn=False)
LETTERS = ["a", "e", "i", "o", "u", "w", "y"]
NFFT, HOP, LPC_ORDER = 400, 160, 16


# ── representations: raw-audio segment -> 1-D vector (register new ones here) ──────────────
def _autocorr(w, order):
    return np.array([float(np.dot(w[:len(w) - lag], w[lag:])) for lag in range(order + 1)])


def _levinson(r, order):
    a = np.zeros(order + 1); a[0] = 1.0; e = r[0]
    if e <= 0:
        return a
    for i in range(1, order + 1):
        acc = r[i] + sum(a[j] * r[i - j] for j in range(1, i))
        k = -acc / e; a[1:i] = a[1:i] + k * a[1:i][::-1]; a[i] = k; e *= (1 - k * k)
        if e <= 0:
            break
    return a


def rep_mfcc(seg):
    pcm = (np.asarray(seg, "float32") * 32768.0).astype("int16").tobytes()
    ms = int(len(seg) / SR * 1000)
    b = matcher.extract_features(UtteranceDTO(uuid.uuid4().hex, pcm, SR, 0, ms, ms))
    return np.frombuffer(b, "float32").reshape(-1, _FEAT_DIM).mean(0)


def rep_formant(seg):
    sig = np.asarray(seg, np.float64)
    if sig.size < NFFT:
        sig = np.pad(sig, (0, NFFT - sig.size))
    n = 1 + (len(sig) - NFFT) // HOP
    F1, F2, F3 = [], [], []
    for i in range(n):
        w = sig[i * HOP:i * HOP + NFFT] * np.hamming(NFFT)
        w = np.append(w[0], w[1:] - 0.97 * w[:-1])
        r = _autocorr(w, LPC_ORDER)
        if r[0] == 0:
            continue
        fs = sorted(np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi)
                    for z in np.roots(_levinson(r, LPC_ORDER)) if np.imag(z) > 0.01
                    and 90 < np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi) < 4000
                    and -0.5 * (SR / np.pi) * np.log(np.abs(z) + 1e-12) < 500)
        F1.append(fs[0] if fs else np.nan); F2.append(fs[1] if len(fs) > 1 else np.nan)
        F3.append(fs[2] if len(fs) > 2 else np.nan)
    F1, F2, F3 = np.array(F1), np.array(F2), np.array(F3)
    k = max(1, len(F2) // 3)
    def m(x): return float(np.nanmean(x)) if x.size and not np.all(np.isnan(x)) else 0.0
    o2 = m(F2[:k])
    return np.array([m(F1), m(F2), m(F3), o2, m(F2[k:2 * k]) - o2])


def rep_lpc(seg):
    """LPC cepstrum-ish: raw LPC coefficients averaged over frames (a different physics-adjacent basis)."""
    sig = np.asarray(seg, np.float64)
    if sig.size < NFFT:
        sig = np.pad(sig, (0, NFFT - sig.size))
    n = 1 + (len(sig) - NFFT) // HOP
    coeffs = []
    for i in range(n):
        w = sig[i * HOP:i * HOP + NFFT] * np.hamming(NFFT)
        w = np.append(w[0], w[1:] - 0.97 * w[:-1])
        r = _autocorr(w, 8)
        if r[0] == 0:
            continue
        coeffs.append(_levinson(r, 8)[1:])            # 8 LPC coeffs (drop a[0]=1)
    return np.mean(coeffs, axis=0) if coeffs else np.zeros(8)


REPRESENTATIONS = {"MFCC-24 (baseline)": rep_mfcc, "FORMANT-5 (challenger#1)": rep_formant,
                   "LPC-8 (challenger#2)": rep_lpc}


# ── evaluators ────────────────────────────────────────────────────────────────────────────
def load(session):
    d = {}
    for L in LETTERS:
        cs = []
        for p in sorted((ROOT / "eval" / "v2_raw" / L).glob(f"{L}_{session}_*.npy")):
            seg, pk, du, wy = _analyze(np.load(p))
            if seg is not None:
                cs.append(np.asarray(seg, np.float64))
        d[L] = cs
    return d


def to_xy(feats):
    X, y = [], []
    for L, vs in feats.items():
        for v in vs:
            X.append(v); y.append(L)
    return np.vstack(X).astype(np.float64), y


def loo_1nn(X, y, k=None):
    n = len(y); ok = 0
    for t in range(n):
        tr = [i for i in range(n) if i != t]
        Xtr, xte = X[tr], X[t]; ytr = [y[i] for i in tr]
        mu = Xtr.mean(0); Xc = Xtr - mu; xc = xte - mu
        if k is not None and k < X.shape[1]:
            _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
            Xc = Xc @ Vt[:k].T; xc = xc @ Vt[:k].T
        sd = Xc.std(0) + 1e-9
        d = np.sqrt((((Xc / sd) - (xc / sd)) ** 2).sum(1))
        ok += (ytr[int(np.argmin(d))] == y[t])
    return ok / n


def stability(feats):
    """Advisor's metric: how little a letter's vector moves under rendition change. z-score per rep,
    then mean within-letter pairwise distance (LOWER = more stable). Scale-free -> cross-rep comparable."""
    X, y = to_xy(feats)
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    byL = {}
    for z, L in zip(Z, y):
        byL.setdefault(L, []).append(z)
    within = [np.linalg.norm(vs[i] - vs[j]) for vs in byL.values()
              for i in range(len(vs)) for j in range(i + 1, len(vs))]
    return float(np.mean(within))


def main():
    out = open(ROOT / "logs" / "research-bench-20260705.log", "w", encoding="utf-8", buffering=1)
    def log(*a): print(*a); print(*a, file=out)
    data = load("20260704-105511")
    log("V2 REPRESENTATION BENCH  (session 105511; 7 letters x 7 renditions; chance 14.3%)")
    log("  accuracy = LOO 1-NN 7-letter classification (matched-5d where dim>5)")
    log("  stability = mean within-letter spread, z-scored (LOWER = moves less under rendition)\n")
    log(f"  {'representation':26} {'dim':>4} {'acc(nativedim)':>15} {'acc@5d':>8} {'stability':>10}")
    for name, fn in REPRESENTATIONS.items():
        feats = {L: [fn(s) for s in cs] for L, cs in data.items()}
        X, y = to_xy(feats)
        acc_native = loo_1nn(X, y)
        acc5 = loo_1nn(X, y, k=5)
        stab = stability(feats)
        log(f"  {name:26} {X.shape[1]:>4} {acc_native*100:>14.1f}% {acc5*100:>7.1f}% {stab:>10.2f}")
    log("\nFRAMEWORK: PCM -> representation fn -> same evaluators. Add a challenger = add one fn.")
    log("Formants earned Round 2, NOT 'formants = V2'. Single speaker/session -> DIRECTIONAL.")
    log("Field-grade verdict needs the 2nd full-letter capture (cross-session, leakage-free). DONE")
    out.close()


if __name__ == "__main__":
    main()
