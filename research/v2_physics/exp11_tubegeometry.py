#!/usr/bin/env python
r"""V2-physics EXP-11 — VOCAL-TRACT GEOMETRY (Kelly-Lochbaum tube model) vs formant/MFCC (isolated).
2026-07-05. Advisor proposal: derive the PHYSICAL vocal-tract shape (cross-sectional area ratios) from the
reflection coefficients k_i that Levinson-Durbin computes as a byproduct, and test whether physical
GEOMETRY is a more invariant anchor than acoustic formants.

Physics:
  - Levinson recursion yields reflection coeffs k_i in (-1,1) (PARCOR) = how energy reflects at each
    tube junction. Physically bounded (stable tract).
  - Area recursion (Kelly-Lochbaum): A_{i+1}/A_i = (1 - k_i)/(1 + k_i)   [standard convention]
  - Log-Area-Ratio: LAR_i = log((1 - k_i)/(1 + k_i))  = the classic robust codec parameterization.
Claim to TEST (falsifiable): geometry vector beats FORMANT-5 (65.3% x-session) + MFCC (57.1%) on the
north-star metric AND/OR ranks higher by Fisher ratio. Reads ONLY eval/v2_raw + frozen READ-ONLY. FOREGROUND."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research" / "v2_physics"))

import numpy as np  # noqa: E402

from enroll_letters import _analyze  # noqa: E402
from bench import LETTERS, _autocorr, rep_formant, rep_mfcc  # noqa: E402

SR, NFFT, HOP = 16000, 400, 160
TUBE_ORDER = 8                      # 8 tube sections (a common vocal-tract discretization)


def reflection_coeffs(w, order):
    """Levinson recursion returning the REFLECTION coeffs k_1..k_order (PARCOR), captured per step
    (my bench _levinson overwrites them in the final a[]; here we keep each k_i). k_i in (-1,1)."""
    r = _autocorr(w, order)
    if r[0] == 0:
        return np.zeros(order)
    a = np.zeros(order + 1); a[0] = 1.0; e = r[0]
    ks = []
    for i in range(1, order + 1):
        acc = r[i] + sum(a[j] * r[i - j] for j in range(1, i))
        k = -acc / e
        ks.append(k)
        a[1:i] = a[1:i] + k * a[1:i][::-1]; a[i] = k; e *= (1 - k * k)
        if e <= 0:
            ks += [0.0] * (order - len(ks)); break
    return np.array(ks)


def _frames(sig):
    if sig.size < NFFT:
        sig = np.pad(sig, (0, NFFT - sig.size))
    return [sig[i * HOP:i * HOP + NFFT] for i in range(1 + (len(sig) - NFFT) // HOP)]


def _voiced_ks(seg):
    """Average reflection coeffs over voiced frames (energy above a floor)."""
    sig = np.asarray(seg, np.float64)
    frames = _frames(sig)
    energies = np.array([np.sqrt(np.mean(f ** 2)) for f in frames])
    thr = 0.25 * (energies.max() + 1e-12)
    ks = []
    for f, e in zip(frames, energies):
        if e < thr:
            continue
        w = f * np.hamming(NFFT); w = np.append(w[0], w[1:] - 0.97 * w[:-1])
        k = reflection_coeffs(w, TUBE_ORDER)
        if np.all(np.abs(k) < 0.999):
            ks.append(k)
    return np.mean(ks, axis=0) if ks else np.zeros(TUBE_ORDER)


def rep_reflection(seg):
    return _voiced_ks(seg)                                   # raw PARCOR k_1..k_8


def rep_lar(seg):
    k = np.clip(_voiced_ks(seg), -0.999, 0.999)
    return np.log((1 - k) / (1 + k))                        # log-area-ratio (classic robust form)


def rep_area(seg):
    k = np.clip(_voiced_ks(seg), -0.999, 0.999)
    ratios = (1 - k) / (1 + k)                              # per-section area ratio A_{i+1}/A_i
    areas = np.cumprod(ratios)                              # cumulative tube shape
    return areas / (np.linalg.norm(areas) + 1e-12)         # normalized shape (volume-invariant)


REPS = {"MFCC-24": rep_mfcc, "FORMANT-5 (champion)": rep_formant,
        "REFLECTION-8 (PARCOR)": rep_reflection, "LAR-8 (log-area-ratio)": rep_lar,
        "AREA-8 (tube shape)": rep_area}


def sessions_full():
    per = {}
    for L in LETTERS:
        for p in (ROOT / "eval" / "v2_raw" / L).glob(f"{L}_*.npy"):
            per.setdefault(p.stem.split("_")[1], set()).add(L)
    return sorted(t for t, ls in per.items() if set(LETTERS) <= ls)


def build(tag, reps):
    d = {r: {L: [] for L in LETTERS} for r in reps}
    for L in LETTERS:
        for p in sorted((ROOT / "eval" / "v2_raw" / L).glob(f"{L}_{tag}_*.npy")):
            seg, pk, du, wy = _analyze(np.load(p))
            if seg is None:
                continue
            s = np.asarray(seg, np.float64)
            for r, fn in reps.items():
                d[r][L].append(fn(s))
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
    perL = {}
    ok = 0
    for q, yl in zip(B, yte):
        pred = ytr[int(np.argmin(np.sqrt(((A - q) ** 2).sum(1))))]
        ok += (pred == yl); perL.setdefault(yl, [0, 0]); perL[yl][1] += 1; perL[yl][0] += (pred == yl)
    return ok / len(yte), perL


def fisher_vec(byL):
    """Per-dimension Fisher summed -> a single 'identity content' score for a whole vector rep."""
    dims = len(next(iter(byL.values()))[0])
    tot = 0.0
    for d in range(dims):
        means, wv = [], []
        for L in LETTERS:
            vals = np.array([v[d] for v in byL[L]])
            means.append(vals.mean()); wv.append(vals.var())
        tot += np.var(means) / (np.mean(wv) + 1e-12)
    return tot / dims                                        # avg per-dim Fisher (comparable across dims)


def main():
    out = open(ROOT / "logs" / "research-exp11-20260705.log", "w", encoding="utf-8", buffering=1)
    def log(*a): print(*a); print(*a, file=out)
    sess = sessions_full()
    tr = build(sess[-2], REPS); te = build(sess[-1], REPS)
    both = {r: {L: tr[r][L] + te[r][L] for L in LETTERS} for r in REPS}   # pooled for Fisher
    log(f"EXP-11 VOCAL-TRACT GEOMETRY (Kelly-Lochbaum tube)  train={sess[-2]} test={sess[-1]}  chance 14.3%\n")
    log(f"  {'representation':24} {'dim':>4} {'x-session':>10} {'avgFisher':>10}   per-letter")
    for r in REPS:
        acc, perL = xacc(tr[r], te[r])
        fh = fisher_vec(both[r])
        dim = len(tr[r][LETTERS[0]][0])
        pl = " ".join(f"{L}:{perL.get(L,[0,0])[0]}/{perL.get(L,[0,0])[1]}" for L in LETTERS)
        log(f"  {r:24} {dim:>4} {acc*100:>9.1f}% {fh:>10.2f}   {pl}")
    log("\n  CLAIM TEST: does physical GEOMETRY (AREA/LAR/REFLECTION) beat FORMANT-5 (champion) on")
    log("  x-session accuracy or avg-Fisher? If yes -> topology > acoustics (advisor's thesis supported).")
    log("  If no -> geometry is elegant but not more invariant ON THIS DATA. n=1 speaker, 2 sessions. DONE")
    out.close()


if __name__ == "__main__":
    main()
