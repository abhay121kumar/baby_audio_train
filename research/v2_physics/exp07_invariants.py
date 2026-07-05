#!/usr/bin/env python
r"""V2-physics EXP-07 — INVARIANT DISCOVERY via Fisher-ratio on PHYSICAL quantities (isolated; CHARTER.md).
2026-07-05.

Stop arguing which representation; MEASURE which physical quantity carries letter identity. For each scalar
physical feature k, Fisher ratio  I_k = between-letter-variance / within-letter-variance, where within-var
is pooled across BOTH real sessions -> a high score means "changes little for the same letter across days,
changes a lot between letters" = a physical INVARIANT of identity. Dimensionless ratio -> NO dimensionality
confound (unlike exp01). Also tests the exp06 diagnosis: raw dF2 (noisy) vs noise-robust motion (dE/dt on
smooth energy; energy-weighted momentum E*dF2). Reads ONLY eval/v2_raw + frozen READ-ONLY. FAST FOREGROUND."""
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

SR, NFFT, HOP, LPC_ORDER = 16000, 400, 160, 16


def _frames(sig):
    if sig.size < NFFT:
        sig = np.pad(sig, (0, NFFT - sig.size))
    return [sig[i * HOP:i * HOP + NFFT] for i in range(1 + (len(sig) - NFFT) // HOP)]


def _nm(x):
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if x.size and not np.all(np.isnan(x)) else np.nan


def features(seg):
    sig = np.asarray(seg, np.float64)
    frames = _frames(sig)
    F1, F2, F3, B2, resid, energy, cent, zcr = [], [], [], [], [], [], [], []
    mags = []
    for fr in frames:
        w = fr * np.hamming(NFFT)
        we = np.append(w[0], w[1:] - 0.97 * w[:-1])
        energy.append(float(np.sqrt(np.mean(fr ** 2))))
        zcr.append(float(np.mean(np.abs(np.diff(np.sign(fr))) > 0)))
        mag = np.abs(np.fft.rfft(w, NFFT)); mags.append(mag)
        freqs = np.fft.rfftfreq(NFFT, 1 / SR)
        cent.append(float((mag * freqs).sum() / (mag.sum() + 1e-12)))
        r = _autocorr(we, LPC_ORDER)
        if r[0] == 0:
            F1.append(np.nan); F2.append(np.nan); F3.append(np.nan); B2.append(np.nan); resid.append(np.nan); continue
        a = _levinson(r, LPC_ORDER)
        fb = sorted((np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi),
                     -0.5 * (SR / np.pi) * np.log(np.abs(z) + 1e-12))
                    for z in np.roots(a) if np.imag(z) > 0.01)
        fb = [(f, bw) for f, bw in fb if 90 < f < 4000 and bw < 600]
        F1.append(fb[0][0] if len(fb) > 0 else np.nan)
        F2.append(fb[1][0] if len(fb) > 1 else np.nan)
        F3.append(fb[2][0] if len(fb) > 2 else np.nan)
        B2.append(fb[1][1] if len(fb) > 1 else np.nan)
        pred = np.convolve(we, -a[1:], mode="full")[:len(we)]
        resid.append(float(np.sum((we - pred) ** 2) / (np.sum(we ** 2) + 1e-12)))
    F2a, E = np.array(F2), np.array(energy)
    flux = np.mean([np.sqrt(np.sum(np.maximum(mags[i] - mags[i - 1], 0) ** 2)) for i in range(1, len(mags))]) if len(mags) > 1 else 0.0
    # pitch via autocorr on the whole clip
    s0 = sig - np.mean(sig); ac = np.correlate(s0, s0, "full")[len(s0) - 1:]
    lo, hi = SR // 300, SR // 75
    f0 = SR / (np.argmax(ac[lo:hi]) + lo) if ac.size > hi and ac[0] > 0 else np.nan
    # motion features: raw dF2 (noisy) vs robust dE/dt (smooth) vs energy-weighted momentum
    dF2 = np.diff(F2a[~np.isnan(F2a)]) if np.sum(~np.isnan(F2a)) > 1 else np.array([np.nan])
    dE = np.diff(E) if E.size > 1 else np.array([0.0])
    dF2_al = np.diff(F2a) if F2a.size > 1 else np.array([np.nan])   # n-1 gaps
    Ew = E[1:] if E.size > 1 else E                                 # n-1, aligned to the gaps
    mm = ~np.isnan(dF2_al)
    momentum = _nm(Ew[mm] * np.abs(dF2_al[mm])) if np.any(mm) else np.nan   # E-weighted |dF2| (advisor Idea 1)
    B2a = np.array(B2)
    k = max(1, len(F2a) // 3)
    return {
        "F1": _nm(F1), "F2": _nm(F2), "F3": _nm(F3),
        "B2(bandwidth)": _nm(B2a), "Q2(F2/B2 lifetime)": _nm(F2a / (B2a + 1e-9)),
        "residual(excite)": _nm(resid), "flux(energyflow)": float(flux),
        "energy": _nm(E), "F0(pitch)": f0, "zcr": _nm(zcr), "centroid": _nm(cent),
        "dE/dt(robust motion)": _nm(np.abs(dE)),
        "momentum E*dF2(robust)": momentum,
        "dF2 raw(noisy motion)": _nm(np.abs(dF2)),
        "F2onset_slope(targeted)": (_nm(F2a[k:2 * k]) - _nm(F2a[:k])),
    }


FEATS = list(features(np.ones(NFFT * 3)).keys())


def sessions_full():
    per = {}
    for L in LETTERS:
        for p in (ROOT / "eval" / "v2_raw" / L).glob(f"{L}_*.npy"):
            per.setdefault(p.stem.split("_")[1], set()).add(L)
    return sorted(t for t, ls in per.items() if set(LETTERS) <= ls)


def main():
    out = open(ROOT / "logs" / "research-exp07-20260705.log", "w", encoding="utf-8", buffering=1)
    def log(*a): print(*a); print(*a, file=out)
    sess = sessions_full()
    log(f"EXP-07 INVARIANT DISCOVERY  sessions pooled (within-var incl. cross-day): {sess}\n")
    byL = {L: [] for L in LETTERS}
    for L in LETTERS:
        for tag in sess:
            for p in sorted((ROOT / "eval" / "v2_raw" / L).glob(f"{L}_{tag}_*.npy")):
                seg, pk, du, wy = _analyze(np.load(p))
                if seg is not None:
                    byL[L].append(features(np.asarray(seg, np.float64)))
    # Fisher ratio per feature: between-letter var of means / mean within-letter var
    rows = []
    for k in FEATS:
        means, wvar = [], []
        for L in LETTERS:
            vals = np.array([c[k] for c in byL[L]], float)
            vals = vals[~np.isnan(vals)]
            if vals.size < 2:
                continue
            means.append(np.mean(vals)); wvar.append(np.var(vals))
        if len(means) < 2:
            continue
        between = np.var(means); within = np.mean(wvar) + 1e-12
        rows.append((k, between / within))
    rows.sort(key=lambda x: -x[1])
    log("  RANKED physical invariants (Fisher ratio = between-letter / within-letter, higher=carries identity):")
    for k, r in rows:
        log(f"    {r:7.2f}   {k}")
    log("\n  exp06-diagnosis check (motion done right vs wrong):")
    d = dict(rows)
    for k in ("dE/dt(robust motion)", "momentum E*dF2(robust)", "F2onset_slope(targeted)", "dF2 raw(noisy motion)"):
        if k in d:
            log(f"    {d[k]:7.2f}   {k}")
    log("\n  Fisher ratio is dimensionless -> no dimensionality confound. within-var pools BOTH sessions")
    log("  (so high score = invariant ACROSS DAYS). n=1 speaker; per-feature (ignores combinations). DONE")
    out.close()


if __name__ == "__main__":
    main()
