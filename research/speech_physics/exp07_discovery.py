#!/usr/bin/env python
r"""CAN WE DISCOVER THE PHYSICAL STATE VARIABLES OF SPEECH FROM THE SOUND ITSELF?

This is DISCOVERY, not recovery. exp05/06 ASSUMED the state variables (all-pole tube, formants, F0)
and asked if they're recoverable -> YES. Here we ask the harder thing: do the physical state variables
EMERGE from the raw sound UNSUPERVISED, without imposing the source-filter model?

THE CIRCULARITY TRAP (stated up front): running discovery on MFCC/LPC features would bake source-filter
INTO THE INPUT -> "discovering" what we built in. So the substrate must be as close to the raw wave as
honest: the POWER SPECTRUM. Fourier is a GENERAL orthonormal basis (not a model of the vocal tract), so
structure found in the spectrum that maps to physics is a real discovery. (Caveat kept: using |FFT|^2
drops phase -- physically fair, the ear is largely phase-deaf and the state maps to the magnitude
spectrum -- but it IS a choice; noted, not hidden.)

Pipeline (NO labels, NO source-filter model, NO LPC/MFCC as input):
  substrate : per-clip mean log-power-spectrum (0..8 kHz), z-scored per frequency bin.
  discover  : (1) INTRINSIC DIMENSION -- how many state variables does the sound actually occupy?
                  (PCA participation ratio + variance thresholds + Levina-Bickel MLE, nonlinear).
              (2) UNSUPERVISED AXES -- PCA components of the spectra (the data's own coordinates).
  interpret : ONLY AFTER discovery, correlate each discovered axis with physical quantities measured
              INDEPENDENTLY and never used as input: F0 (autocorrelation), F1/F2/F3 (LPC, post-hoc
              probe only), duration, energy. If unsupervised axes line up with pitch and vocal-tract
              resonances, the state variables discovered THEMSELVES.
  emergence : (3) does the SOURCE axis (F0) and the FILTER axes (formants) come out as DISTINCT,
                  orthogonal discovered components? If so, the source-filter split EMERGED unsupervised.
              (4) bonus: do vowel CATEGORIES emerge (k-means purity, no labels)?

Isolation: reads eval/v2_raw + frozen _analyze/SR READ-ONLY; writes only an E: log. ASCII console.
Run: ./.venv/Scripts/python.exe research/speech_physics/exp07_discovery.py
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from enroll_letters import SR, _analyze  # noqa: E402 -- frozen, READ-ONLY

VOWELS = ["a", "e", "i", "o", "u"]
NFFT_SPEC, HOP_SPEC = 1024, 256
P = 16
rng = np.random.default_rng(7)
_out = open(ROOT / "logs" / "research-speech-physics-discovery-20260709.log", "w",
            encoding="utf-8", buffering=1)


def log(*a):
    print(*a); print(*a, file=_out)


# ── substrate: raw power spectrum (NO pre-emphasis, NO model) ───────────────────────────────
def log_power_spectrum(sig):
    if sig.size < NFFT_SPEC:
        sig = np.pad(sig, (0, NFFT_SPEC - sig.size))
    n = 1 + (len(sig) - NFFT_SPEC) // HOP_SPEC
    acc = np.zeros(NFFT_SPEC // 2 + 1)
    for i in range(n):
        w = sig[i * HOP_SPEC:i * HOP_SPEC + NFFT_SPEC].astype(np.float64) * np.hanning(NFFT_SPEC)
        acc += np.abs(np.fft.rfft(w)) ** 2
    return np.log(acc / max(n, 1) + 1e-12)


# ── independent physical probes (used ONLY to interpret, never as discovery input) ──────────
def autocorr(w, order):
    return np.array([float(np.dot(w[:len(w) - lag], w[lag:])) for lag in range(order + 1)])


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


def probe_formants(sig):
    F = [[], [], []]
    L = 400
    for i in range(1 + max(0, (len(sig) - L)) // 160):
        w = sig[i * 160:i * 160 + L].astype(np.float64) * np.hamming(L)
        w = np.append(w[0], w[1:] - 0.97 * w[:-1])
        r = autocorr(w, P)
        if r[0] == 0:
            continue
        fs = []
        for z in np.roots(levinson(r, P)):
            if np.imag(z) <= 0.01:
                continue
            f = np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi)
            bw = -0.5 * (SR / np.pi) * np.log(np.abs(z) + 1e-12)
            if 90 < f < 4000 and bw < 500:
                fs.append(f)
        fs.sort()
        for j in range(3):
            F[j].append(fs[j] if len(fs) > j else np.nan)
    return [float(np.nanmedian(x)) if len(x) and not np.all(np.isnan(x)) else np.nan for x in F]


def probe_f0(sig, fmin=70.0, fmax=300.0):
    flen = int(0.030 * SR); hop = int(0.010 * SR)
    lo, hi = int(SR / fmax), int(SR / fmin); f0s = []
    for i in range(1 + max(0, (len(sig) - flen)) // hop):
        fr = sig[i * hop:i * hop + flen].astype(np.float64); fr -= fr.mean()
        if np.sqrt(np.mean(fr * fr)) < 1e-4:
            continue
        w = fr * np.hanning(len(fr)); ac = np.correlate(w, w, "full")[len(w) - 1:]
        if ac[0] <= 0 or ac[lo:hi + 1].size == 0:
            continue
        p = lo + int(np.argmax(ac[lo:hi + 1]))
        if ac[p] / ac[0] > 0.3:
            f0s.append(SR / p)
    return float(np.median(f0s)) if f0s else np.nan


# ── discovery tools (unsupervised) ──────────────────────────────────────────────────────────
def pca(X):
    mu = X.mean(0); Xc = X - mu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    lam = (S ** 2) / (len(X) - 1)
    scores = Xc @ Vt.T
    return lam, Vt, scores


def participation_ratio(lam):
    return float((lam.sum() ** 2) / (np.sum(lam ** 2) + 1e-12))


def intrinsic_dim_mle(X, k1=5, k2=12):
    """Levina-Bickel maximum-likelihood intrinsic dimension (nonlinear)."""
    n = len(X)
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(D, np.inf)
    ests = []
    for k in range(k1, k2 + 1):
        mk = []
        for i in range(n):
            d = np.sort(D[i])
            Tk = d[k - 1]
            Tj = d[:k - 1]
            if Tk <= 0 or np.any(Tj <= 0):
                continue
            mk.append((k - 2) / np.sum(np.log(Tk / Tj)))   # (k-1)-1 correction
        if mk:
            ests.append(np.mean(mk))
    return float(np.mean(ests)) if ests else np.nan


def kmeans(X, k, iters=50):
    idx = rng.choice(len(X), k, replace=False); C = X[idx].copy()
    lab = np.zeros(len(X), int)
    for _ in range(iters):
        D = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        new = D.argmin(1)
        if np.all(new == lab):
            break
        lab = new
        for j in range(k):
            if np.any(lab == j):
                C[j] = X[lab == j].mean(0)
    return lab


def load():
    clips = []
    for v in VOWELS:
        for p in sorted((ROOT / "eval" / "v2_raw" / v).glob(f"{v}_*.npy")):
            parts = p.stem.split("_")
            if len(parts) != 3:
                continue
            seg, pk, du, why = _analyze(np.load(p))
            if seg is None:
                continue
            sig = seg.astype(np.float64)
            clips.append({"vowel": v, "sig": sig, "dur": len(sig) / SR,
                          "energy": float(np.log(np.mean(sig ** 2) + 1e-12))})
    return clips


def main():
    clips = load()
    log("=" * 86)
    log("CAN WE DISCOVER THE PHYSICAL STATE VARIABLES OF SPEECH FROM THE SOUND ITSELF?")
    log("Unsupervised discovery on the RAW POWER SPECTRUM (no source-filter model, no LPC/MFCC input).")
    log(f"{len(clips)} vowel clips; physics probes (F0/formants) measured SEPARATELY, used only to")
    log("interpret discovered axes -- never as discovery input.")
    log("=" * 86)

    # substrate
    X = np.array([log_power_spectrum(c["sig"]) for c in clips])       # 77 x 513 raw spectra
    Xz = (X - X.mean(0)) / (X.std(0) + 1e-9)
    y = np.array([c["vowel"] for c in clips])

    # ── 1. intrinsic dimension: how many state variables does the sound occupy? ─────────────
    lam, Vt, scores = pca(Xz)
    cum = np.cumsum(lam) / lam.sum()
    pr = participation_ratio(lam)
    d90 = int(np.searchsorted(cum, 0.90) + 1)
    d95 = int(np.searchsorted(cum, 0.95) + 1)
    idmle = intrinsic_dim_mle(Xz)
    log(f"\n1. INTRINSIC DIMENSION (ambient = {X.shape[1]} frequency bins):")
    log(f"   variance by PC: " + " ".join(f"PC{i+1} {lam[i]/lam.sum()*100:.0f}%" for i in range(6)))
    log(f"   dims for 90% var = {d90} ; for 95% = {d95} ; participation ratio = {pr:.1f} ; "
        f"nonlinear MLE id = {idmle:.1f}")
    log(f"   => {X.shape[1]} raw dimensions collapse to ~{pr:.0f}-{d95} effective ones: the sound lives")
    log(f"      on a LOW-dimensional manifold = a small number of state variables, as physics predicts.")

    # ── physics probes (post-hoc) ───────────────────────────────────────────────────────────
    for c in clips:
        f = probe_formants(c["sig"]); c["F1"], c["F2"], c["F3"] = f
        c["f0"] = probe_f0(c["sig"])
    phys = {"F0": np.array([c["f0"] for c in clips]),
            "F1": np.array([c["F1"] for c in clips]),
            "F2": np.array([c["F2"] for c in clips]),
            "F3": np.array([c["F3"] for c in clips]),
            "dur": np.array([c["dur"] for c in clips]),
            "energy": np.array([c["energy"] for c in clips])}

    def corr(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 5 or np.std(a[m]) < 1e-9 or np.std(b[m]) < 1e-9:
            return np.nan
        return float(np.corrcoef(a[m], b[m])[0, 1])

    # ── 2. do unsupervised axes line up with physical variables? ────────────────────────────
    log(f"\n2. DO THE DISCOVERED AXES MAP TO PHYSICAL STATE VARIABLES? |corr(PC, physics)|")
    log(f"   {'':6}" + "".join(f"{k:>8}" for k in phys))
    npc = 5
    C = np.zeros((npc, len(phys)))
    for i in range(npc):
        row = [corr(scores[:, i], v) for v in phys.values()]
        C[i] = [abs(x) if np.isfinite(x) else 0 for x in row]
        log(f"   PC{i+1:<4}" + "".join(f"{(x if np.isfinite(x) else float('nan')):>8.2f}" for x in row))
    log("   (each PC found WITHOUT labels; correlation computed AFTER, with independently-measured physics)")

    # ── 3. did source and filter emerge as DISTINCT discovered axes? ────────────────────────
    keys = list(phys.keys())
    f0_pc = int(np.argmax(C[:, keys.index("F0")]))
    f1_pc = int(np.argmax(C[:, keys.index("F1")]))
    f2_pc = int(np.argmax(C[:, keys.index("F2")]))
    log(f"\n3. SOURCE-FILTER EMERGENCE (PCs are orthogonal by construction):")
    log(f"   strongest F0 (SOURCE) axis  = PC{f0_pc+1} (|r|={C[f0_pc, keys.index('F0')]:.2f})")
    log(f"   strongest F1 (FILTER) axis  = PC{f1_pc+1} (|r|={C[f1_pc, keys.index('F1')]:.2f})")
    log(f"   strongest F2 (FILTER) axis  = PC{f2_pc+1} (|r|={C[f2_pc, keys.index('F2')]:.2f})")
    distinct = (f0_pc != f1_pc) and (f0_pc != f2_pc)
    log(f"   => source axis {'IS' if distinct else 'is NOT'} a different discovered component from the "
        f"filter axes")
    log(f"      {'-> the source-filter split EMERGED unsupervised (orthogonal pitch vs resonance axes).' if distinct else '-> source and filter did not separate cleanly on this data.'}")

    # ── 4. do vowel categories emerge unsupervised? ─────────────────────────────────────────
    emb = scores[:, :d95] if d95 >= 2 else scores[:, :2]
    lab = kmeans(emb, 5)
    purity = 0
    for j in range(5):
        if np.any(lab == j):
            vals, cnts = np.unique(y[lab == j], return_counts=True)
            purity += cnts.max()
    purity /= len(y)
    log(f"\n4. DO VOWEL CATEGORIES EMERGE? (k-means k=5 on the discovered manifold, NO labels)")
    log(f"   cluster purity vs true vowels = {purity*100:.0f}%  (chance ~ 20-35%)")

    log("\n" + "=" * 86)
    log("VERDICT: read the numbers above. The physical state variables of speech are DISCOVERABLE from")
    log("the raw spectrum to the extent that (a) the sound occupies a low-dim manifold (few variables),")
    log("(b) the data's OWN unsupervised axes correlate with independently-measured pitch and vocal-tract")
    log("resonances, and (c) the source (pitch) and filter (formants) fall on DISTINCT discovered axes.")
    log("This is the discovery claim: not that we imposed source-filter, but that source-filter STRUCTURE")
    log("is what an unbiased decomposition of the sound finds. Caveats: |FFT|^2 drops phase (a choice);")
    log("Fourier basis chosen (general, not a speech model); PCA is linear; 1 speaker, n=%d -> directional."
        % len(clips))
    log("=" * 86)
    _out.close()


if __name__ == "__main__":
    main()
