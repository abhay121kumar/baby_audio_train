#!/usr/bin/env python
r"""V2-physics EXP-06 — PHYSICS DECOMPOSITION + ablation (isolated; CHARTER.md). 2026-07-05.

The advisor's centerpiece: don't ASSUME which physical quantity carries identity — MEASURE it. Build a
per-clip state vector from SEPARATE physical components, then remove ONE component at a time and measure
the cross-session accuracy drop. The drop = that component's contribution to letter identity ON OUR DATA.

Components (each a small block; the wave decomposed by physics, not by a black box):
  F      formant positions F1/F2/F3 (resonance = vocal-tract shape)
  dF     formant VELOCITY dF1/dF2/dF3 (motion, advisor Exp-2: Y's F2 rises, I's is flat)
  ddF    formant CURVATURE (acceleration, advisor Exp-3: articulators move on curves)
  gd     group-delay proxy (energy dwell time in the tract; advisor Exp-5)
  flux   spectral flux (energy-flow rate; advisor Exp-1 energy velocity)
  res    LPC-residual energy ratio (source/excitation vs filter; advisor Exp-7)
Cross-session (Jul-4 train / Jul-5 test) LOO-free 1-NN. Reads ONLY eval/v2_raw + frozen READ-ONLY.
FAST FOREGROUND (no Monitor/bg/C:)."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research" / "v2_physics"))

import numpy as np  # noqa: E402

from enroll_letters import _analyze  # noqa: E402
from bench import LETTERS, _autocorr, _levinson  # noqa: E402 -- reuse primitives (isolated)

SR, NFFT, HOP, LPC_ORDER = 16000, 400, 160, 16


def _frames(sig):
    if sig.size < NFFT:
        sig = np.pad(sig, (0, NFFT - sig.size))
    n = 1 + (len(sig) - NFFT) // HOP
    return [sig[i * HOP:i * HOP + NFFT] for i in range(n)]


def _formant_track(sig):
    F1, F2, F3, resid, gd = [], [], [], [], []
    for fr in _frames(sig):
        w = fr * np.hamming(NFFT)
        w = np.append(w[0], w[1:] - 0.97 * w[:-1])
        r = _autocorr(w, LPC_ORDER)
        if r[0] == 0:
            F1.append(np.nan); F2.append(np.nan); F3.append(np.nan); resid.append(np.nan); gd.append(np.nan)
            continue
        a = _levinson(r, LPC_ORDER)
        roots = [z for z in np.roots(a) if np.imag(z) > 0.01]
        fs = sorted((np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi),
                     -0.5 * (SR / np.pi) * np.log(np.abs(z) + 1e-12)) for z in roots)
        fs = [(f, bw) for f, bw in fs if 90 < f < 4000 and bw < 500]
        F1.append(fs[0][0] if len(fs) > 0 else np.nan)
        F2.append(fs[1][0] if len(fs) > 1 else np.nan)
        F3.append(fs[2][0] if len(fs) > 2 else np.nan)
        gd.append(fs[1][1] if len(fs) > 1 else np.nan)          # F2 bandwidth ~ inverse dwell -> group-delay proxy
        # LPC residual energy ratio: how much energy the all-pole filter does NOT explain (excitation)
        pred = np.convolve(w, -a[1:], mode="full")[:len(w)]
        resid.append(float(np.sum((w - pred) ** 2) / (np.sum(w ** 2) + 1e-12)))
    return (np.array(F1), np.array(F2), np.array(F3), np.array(resid), np.array(gd))


def _flux(sig):
    mags = [np.abs(np.fft.rfft(fr * np.hamming(NFFT), NFFT)) for fr in _frames(sig)]
    if len(mags) < 2:
        return 0.0
    return float(np.mean([np.sqrt(np.sum(np.maximum(mags[i] - mags[i - 1], 0) ** 2))
                          for i in range(1, len(mags))]))


def _m(x):
    return float(np.nanmean(x)) if x.size and not np.all(np.isnan(x)) else 0.0


def components(seg):
    """Return dict component -> sub-vector. Concatenated = the full physics state vector."""
    sig = np.asarray(seg, np.float64)
    F1, F2, F3, resid, gd = _formant_track(sig)
    def deriv(x): return np.diff(x[~np.isnan(x)]) if np.sum(~np.isnan(x)) > 1 else np.array([0.0])
    def dd(x):
        d = deriv(x); return np.diff(d) if d.size > 1 else np.array([0.0])
    return {
        "F":    np.array([_m(F1), _m(F2), _m(F3)]),
        "dF":   np.array([_m(deriv(F1)), _m(deriv(F2)), _m(deriv(F3))]),
        "ddF":  np.array([_m(dd(F1)), _m(dd(F2)), _m(dd(F3))]),
        "gd":   np.array([_m(gd)]),
        "flux": np.array([_flux(sig)]),
        "res":  np.array([_m(resid)]),
    }


COMPS = ["F", "dF", "ddF", "gd", "flux", "res"]


def sessions_full():
    per = {}
    for L in LETTERS:
        for p in (ROOT / "eval" / "v2_raw" / L).glob(f"{L}_*.npy"):
            per.setdefault(p.stem.split("_")[1], set()).add(L)
    return sorted(t for t, ls in per.items() if set(LETTERS) <= ls)


def load(tag):
    d = {}
    for L in LETTERS:
        cs = []
        for p in sorted((ROOT / "eval" / "v2_raw" / L).glob(f"{L}_{tag}_*.npy")):
            seg, pk, du, wy = _analyze(np.load(p))
            if seg is not None:
                cs.append(components(np.asarray(seg, np.float64)))
        d[L] = cs
    return d


def assemble(clip, use):
    return np.concatenate([clip[c] for c in COMPS if c in use])


def xacc(tr, te, use):
    Xtr, ytr, Xte, yte = [], [], [], []
    for L, cs in tr.items():
        for c in cs:
            Xtr.append(assemble(c, use)); ytr.append(L)
    for L, cs in te.items():
        for c in cs:
            Xte.append(assemble(c, use)); yte.append(L)
    Xtr, Xte = np.vstack(Xtr), np.vstack(Xte)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    ok = sum(ytr[int(np.argmin(np.sqrt(((A - q) ** 2).sum(1))))] == yl for q, yl in zip(B, yte))
    return ok / len(yte)


def main():
    out = open(ROOT / "logs" / "research-exp06-20260705.log", "w", encoding="utf-8", buffering=1)
    def log(*a): print(*a); print(*a, file=out)
    full = sessions_full()
    if len(full) < 2:
        log("need 2 full sessions. have: " + str(full) + " DONE"); out.close(); return
    tr, te = load(full[-2]), load(full[-1])
    log(f"EXP-06 PHYSICS ABLATION  train={full[-2]} test={full[-1]}  (chance 14.3%)\n")
    base = xacc(tr, te, set(COMPS))
    log(f"  FULL physics state ({'+'.join(COMPS)}) = {base*100:.1f}%\n")
    log("  ablation (remove ONE component; drop = its contribution to letter identity):")
    contrib = []
    for c in COMPS:
        acc = xacc(tr, te, set(COMPS) - {c})
        contrib.append((c, base - acc))
        log(f"    without {c:5} = {acc*100:5.1f}%   drop {(base-acc)*100:+5.1f}")
    log("\n  each component ALONE:")
    for c in COMPS:
        log(f"    {c:5} only = {xacc(tr, te, {c})*100:5.1f}%")
    contrib.sort(key=lambda x: -x[1])
    log("\n  ranked contribution: " + ", ".join(f"{c}{d*100:+.0f}" for c, d in contrib))
    log("  physics-measured, not assumed: the biggest drops ARE the letter-identity carriers. n=1 speaker.")
    log("DONE")
    out.close()


if __name__ == "__main__":
    main()
