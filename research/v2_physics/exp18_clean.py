#!/usr/bin/env python
r"""V2-physics EXP-18 — CONTROLLED formant-DTW: resolve the exp16/exp17 baseline inconsistency + clean
bandwidth/derivative/combined, with margin distributions (isolated; CHARTER.md). 2026-07-05.

Advisor #1: exp16 formant-traj-DTW=69.4% vs exp17 beta=0=57.1% CAN'T both be 'plain formant-traj-DTW'.
Fix: ONE consistent RAW-frame pipeline (exp16-style: interpolated frames, NO cubic smoothing), vary ONLY
the local cost. If PLAIN reproduces ~69.4% -> confound (cubic smoothing) confirmed & resolved; then the
bandwidth number is on a trustworthy baseline.
Variants: PLAIN · BW(1/B per-formant, advisor #2) · DERIV(+velocity from lightly-smoothed track, #7) ·
BW+DERIV(shared confidence on position AND velocity, #4). + margin distribution (#7): Δ = d_nearest_wrong
- d_correct_class per clip (>0 correct won; near 0 = borderline). Reads ONLY eval/v2_raw + frozen. FOREGROUND."""
from __future__ import annotations

import pathlib
import sys
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research" / "v2_physics"))

import numpy as np  # noqa: E402

from enroll_letters import SR, _analyze  # noqa: E402
from core.dto import UtteranceDTO  # noqa: E402
from infrastructure.acoustic import MfccDtwMatcher, _FEAT_DIM  # noqa: E402
from bench import LETTERS, _autocorr as ac, _levinson  # noqa: E402

matcher = MfccDtwMatcher(use_cmn=False)
NFFT, HOP, MAXLEN = 400, 160, 18


def formant_raw(seg):
    """exp16-style RAW frames: interpolate NaNs, NO cubic smoothing. Returns F(T,3), meanB(3), mfcc(T,24)."""
    sig = np.asarray(seg, np.float64)
    if sig.size < NFFT:
        sig = np.pad(sig, (0, NFFT - sig.size))
    F, B, E = [], [], []
    for i in range(1 + (len(sig) - NFFT) // HOP):
        fr = sig[i * HOP:i * HOP + NFFT]; E.append(np.sqrt(np.mean(fr ** 2)))
        w = fr * np.hamming(NFFT); w = np.append(w[0], w[1:] - 0.97 * w[:-1])
        r = ac(w, 16)
        if r[0] == 0:
            F.append([np.nan] * 3); B.append([np.nan] * 3); continue
        fb = sorted((np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi),
                     -0.5 * (SR / np.pi) * np.log(np.abs(z) + 1e-12))
                    for z in np.roots(_levinson(r, 16)) if np.imag(z) > 0.01)
        fb = [(f, bw) for f, bw in fb if 90 < f < 4000 and bw < 600]
        F.append([fb[k][0] if len(fb) > k else np.nan for k in range(3)])
        B.append([fb[k][1] if len(fb) > k else np.nan for k in range(3)])
    F = np.array(F); B = np.array(B); E = np.array(E)
    keep = E >= 0.2 * (E.max() + 1e-9)
    if keep.any():
        F, B = F[keep], B[keep]
    for d in range(3):
        col = F[:, d]; m = ~np.isnan(col)
        F[:, d] = np.interp(np.arange(len(col)), np.where(m)[0], col[m]) if m.sum() >= 2 \
            else np.full(len(col), [500, 1500, 2500][d])
    if len(F) > MAXLEN:
        idx = np.linspace(0, len(F) - 1, MAXLEN).astype(int); F, B = F[idx], B[idx]
    meanB = np.array([np.nanmean(B[:, d]) if np.any(~np.isnan(B[:, d])) else 300.0 for d in range(3)])
    return F, meanB


def mfcc_raw(seg):
    ms = int(len(seg) / SR * 1000)
    pcm = (np.asarray(seg, "float32") * 32768.0).astype("int16").tobytes()
    m = np.frombuffer(matcher.extract_features(UtteranceDTO(uuid.uuid4().hex, pcm, SR, 0, ms, ms)),
                      "float32").reshape(-1, _FEAT_DIM)
    return m[np.linspace(0, len(m) - 1, min(MAXLEN, len(m))).astype(int)] if len(m) > MAXLEN else m


def dtw(A, B):
    C = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    n, m = C.shape; D = np.full((n + 1, m + 1), np.inf); D[0, 0] = 0.0
    for i in range(1, n + 1):
        Di, Dp, Ci = D[i], D[i - 1], C[i - 1]
        for j in range(1, m + 1):
            Di[j] = Ci[j - 1] + min(Dp[j], Di[j - 1], Dp[j - 1])
    return D[n, m] / (n + m)


def sessions_full():
    per = {}
    for L in LETTERS:
        for p in (ROOT / "eval" / "v2_raw" / L).glob(f"{L}_*.npy"):
            per.setdefault(p.stem.split("_")[1], set()).add(L)
    return sorted(t for t, ls in per.items() if set(LETTERS) <= ls)


def load(tag):
    out = []
    for L in LETTERS:
        for p in sorted((ROOT / "eval" / "v2_raw" / L).glob(f"{L}_{tag}_*.npy")):
            seg, pk, du, wy = _analyze(np.load(p))
            if seg is not None:
                s = np.asarray(seg, np.float64)
                F, mB = formant_raw(s)
                out.append((L, F, mB, mfcc_raw(s)))
    return out


def build(entry, kind, muF, sdF, muD, sdD, beta=1.0):
    L, F, mB, mfcc = entry
    if kind == "MFCC":
        return mfcc
    Fz = (F - muF) / sdF
    w = np.sqrt((1.0 / (mB + 1e-6)) / (1.0 / (mB + 1e-6)).sum() * 3)   # per-formant confidence weight
    if kind == "PLAIN":
        return Fz
    if kind == "BW":
        return Fz * w
    # velocity from lightly-smoothed (MA-3) raw track
    sm = np.copy(F)
    if len(F) >= 3:
        sm = np.vstack([np.convolve(F[:, d], np.ones(3) / 3, "same") for d in range(3)]).T
    D = np.diff(sm, axis=0, prepend=sm[:1]); Dz = (D - muD) / sdD
    if kind == "DERIV":
        return np.concatenate([Fz, np.sqrt(beta) * Dz], axis=1)
    if kind == "BW+DERIV":
        return np.concatenate([Fz * w, np.sqrt(beta) * Dz * w], axis=1)
    raise ValueError(kind)


def evaluate(train, test, kind, stats, beta=1.0):
    tr = [(L, build(e, kind, *stats, beta)) for e in train for L in [e[0]]]
    te = [(L, build(e, kind, *stats, beta)) for e in test for L in [e[0]]]
    ok = 0; deltas = []
    for yl, q in te:
        dcls = {}
        for L, r in tr:
            dd = dtw(q, r)
            if dd < dcls.get(L, np.inf):
                dcls[L] = dd
        pred = min(dcls, key=dcls.get)
        ok += (pred == yl)
        d_true = dcls[yl]
        d_wrong = min(v for L, v in dcls.items() if L != yl)
        deltas.append(d_wrong - d_true)                # >0: correct class closer (good)
    deltas = np.array(deltas)
    return ok / len(te), deltas


def main():
    out = open(ROOT / "logs" / "research-exp18-20260705.log", "w", encoding="utf-8", buffering=1)
    def log(*a): print(*a); print(*a, file=out)
    s = sessions_full(); train, test = load(s[-2]), load(s[-1])
    allF = np.vstack([e[1] for e in train]); muF, sdF = allF.mean(0), allF.std(0) + 1e-9
    sm = []
    for e in train:
        F = e[1]
        sm.append(np.diff(F, axis=0, prepend=F[:1]))
    allD = np.vstack(sm); muD, sdD = allD.mean(0), allD.std(0) + 1e-9
    stats = (muF, sdF, muD, sdD)
    log(f"EXP-18 CONTROLLED formant-DTW  train={s[-2]} test={s[-1]}  chance 14.3% (RAW frames, no cubic)\n")
    log(f"  {'variant':12} {'x-session':>10} {'meanDlt':>8} {'borderline|Dlt|<0.3':>18}")
    for kind in ("PLAIN", "BW", "DERIV", "BW+DERIV", "MFCC"):
        acc, deltas = evaluate(train, test, kind, stats)
        border = int(np.sum(np.abs(deltas) < 0.3))
        log(f"  {kind:12} {acc*100:>9.1f}% {deltas.mean():>8.2f} {border:>15}/{len(deltas)}")
    log("\n  SANITY: PLAIN should ~= exp16's 69.4% -> confirms the exp17 57% was the cubic-smoothing confound.")
    log("  meanDlt up (vs PLAIN) = better SEPARATION (not just borderline flips); borderline count = fragility.")
    log("  n=1 speaker, 2 sessions. DONE")
    out.close()


if __name__ == "__main__":
    main()
