#!/usr/bin/env python
r"""V2-physics EXP-13 — SCALE-INVARIANCE / cross-speaker MECHANISM test (isolated; CHARTER.md). 2026-07-05.

Advisor-B thesis: formant-5 will shatter with a 2nd speaker because vocal-tract-length (VTL) scales all
formants by ~1/alpha; formant RATIOS / LOG-DIFFERENTIALS cancel alpha. We have ONE speaker -> can't test
cross-speaker for real. So test the MECHANISM synthetically: warp VTL by RESAMPLING each test clip
(re-extract formants from the warped SIGNAL -> not a tautology), train on unwarped, test on warped.
Measure (a) within-speaker cost of normalization and (b) robustness to the warp.
CRITICAL CAVEATS (not blind trust): uniform-tube law is schwa-only (real vowels don't scale uniformly);
resampling also shifts pitch/duration (imperfect VTL proxy); ratios discard within-speaker abs info.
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
    """Energy-weighted F1,F2,F3 (the current-best aggregation)."""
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
        out.append(float(np.sum(w[m] * col[m]) / (np.sum(w[m]) + 1e-9)) if m.any() else 0.0)
    return np.array(out)   # [F1,F2,F3]


def warp(seg, beta):
    """Resample by beta (VTL proxy): beta<1 shortens signal -> formants scale UP ~1/beta."""
    n = len(seg); m = max(8, int(n * beta))
    return np.interp(np.linspace(0, n - 1, m), np.arange(n), seg)


def reps_from_F(F):
    F1, F2, F3 = np.maximum(F, 1e-6)
    return {
        "ABS-FORMANT-3":  np.array([F1, F2, F3]),                      # scale-DEPENDENT
        "RATIO":          np.array([F2 / F1, F3 / F2, F3 / F1]),       # dimensionless
        "LOGDIFF":        np.array([np.log(F2) - np.log(F1), np.log(F3) - np.log(F2)]),
    }


REPNAMES = ["ABS-FORMANT-3", "RATIO", "LOGDIFF"]


def sessions_full():
    per = {}
    for L in LETTERS:
        for p in (ROOT / "eval" / "v2_raw" / L).glob(f"{L}_*.npy"):
            per.setdefault(p.stem.split("_")[1], set()).add(L)
    return sorted(t for t, ls in per.items() if set(LETTERS) <= ls)


def collect(tag, beta=None):
    """-> {repname: {L:[vecs]}} ; beta warps the signal before feature extraction."""
    d = {r: {L: [] for L in LETTERS} for r in REPNAMES}
    for L in LETTERS:
        for p in sorted((ROOT / "eval" / "v2_raw" / L).glob(f"{L}_{tag}_*.npy")):
            seg, pk, du, wy = _analyze(np.load(p))
            if seg is None:
                continue
            s = np.asarray(seg, np.float64)
            if beta is not None:
                s = warp(s, beta)
            rr = reps_from_F(ewF(s))
            for r in REPNAMES:
                d[r][L].append(rr[r])
    return d


def xacc(tr, te):
    Xtr, ytr, Xte, yte = [], [], [], []
    for L in LETTERS:
        for v in tr[L]:
            Xtr.append(v); ytr.append(L)
        for v in te[L]:
            Xte.append(v); yte.append(L)
    Xtr, Xte = np.vstack(Xtr), np.vstack(Xte)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    return sum(ytr[int(np.argmin(np.sqrt(((A - q) ** 2).sum(1))))] == yl for q, yl in zip(B, yte)) / len(yte)


def main():
    out = open(ROOT / "logs" / "research-exp13-20260705.log", "w", encoding="utf-8", buffering=1)
    def log(*a): print(*a); print(*a, file=out)
    sess = sessions_full()
    tr = collect(sess[-2])                                    # train = unwarped
    te0 = collect(sess[-1])                                   # test unwarped (within-speaker baseline)
    te_s = collect(sess[-1], beta=0.85)                       # test warped: shorter tract (formants up ~18%)
    te_l = collect(sess[-1], beta=1.18)                       # test warped: longer tract (formants down)
    log(f"EXP-13 SCALE-INVARIANCE  train={sess[-2]}(unwarped)  test={sess[-1]}  chance 14.3%")
    log("  VTL warp = resample (re-extract formants from warped signal). PROXY: also shifts pitch/duration.\n")
    log(f"  {'representation':16} {'within-spk':>11} {'warp0.85':>9} {'warp1.18':>9} {'avg-drop':>9}")
    for r in REPNAMES:
        a0 = xacc(tr[r], te0[r]); a1 = xacc(tr[r], te_s[r]); a2 = xacc(tr[r], te_l[r])
        drop = a0 - (a1 + a2) / 2
        log(f"  {r:16} {a0*100:>10.1f}% {a1*100:>8.1f}% {a2*100:>8.1f}% {drop*100:>+8.1f}")
    log("\n  READ: within-spk column = COST of normalization (ratios/logdiff may lose abs info).")
    log("  avg-drop under warp = the cross-speaker MECHANISM: scale-invariant reps SHOULD drop less.")
    log("  If ABS drops hard but RATIO/LOGDIFF hold -> alpha-cancellation works (promising for speaker#2).")
    log("  If RATIO/LOGDIFF also drop -> real VTL isn't a uniform scale (my critique). n=1 speaker; PROXY. DONE")
    out.close()


if __name__ == "__main__":
    main()
