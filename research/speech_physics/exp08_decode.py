#!/usr/bin/env python
r"""FOLLOW-UP to exp07: is each physical state variable PRESENT+DECODABLE from the sound's own
discovered coordinates, and does the SOURCE variable (F0) emerge in a model-free periodicity view?

exp07 found: filter variables (F2 |r|=0.85, energy 0.86) emerge as unsupervised axes of the raw
spectrum, but PITCH (F0) does NOT align with any single linear axis (best 0.28) -> source-filter did
NOT separate under linear PCA. Open question: is F0 ABSENT from the substrate, or PRESENT but
distributed/nonlinear (pitch = a harmonic-comb SHIFT, nonlinear in fixed frequency bins)?

Two tests, still unsupervised, still no source-filter model:
  1. DECODE (presence): linear least-squares R^2 of each physical variable regressed on the top-K
     discovered spectral PCs. High R^2 = the variable IS in the sound's coordinates (discoverable),
     even if not on ONE axis. Separates "not there" from "there but distributed".
  2. MODEL-FREE PERIODICITY VIEW: discover on the raw waveform AUTOCORRELATION (self-similarity is a
     signal statistic, not a speech model). Does an unsupervised axis of the ACF align with F0? If so,
     the SOURCE variable is discoverable from the sound too -- it just needs the periodicity-revealing
     (but still model-free) view, i.e. a DIFFERENT chart of the same manifold.

Isolation: reads eval/v2_raw + frozen _analyze/SR READ-ONLY; writes only an E: log. ASCII console.
Run: ./.venv/Scripts/python.exe research/speech_physics/exp08_decode.py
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
NFFT_SPEC, HOP_SPEC, P, MAXLAG = 1024, 256, 16, 400
_out = open(ROOT / "logs" / "research-speech-physics-decode-20260709.log", "w",
            encoding="utf-8", buffering=1)


def log(*a):
    print(*a); print(*a, file=_out)


def log_power_spectrum(sig):
    if sig.size < NFFT_SPEC:
        sig = np.pad(sig, (0, NFFT_SPEC - sig.size))
    n = 1 + (len(sig) - NFFT_SPEC) // HOP_SPEC
    acc = np.zeros(NFFT_SPEC // 2 + 1)
    for i in range(n):
        w = sig[i * HOP_SPEC:i * HOP_SPEC + NFFT_SPEC].astype(np.float64) * np.hanning(NFFT_SPEC)
        acc += np.abs(np.fft.rfft(w)) ** 2
    return np.log(acc / max(n, 1) + 1e-12)


def acf(sig):
    s = sig.astype(np.float64) - sig.mean()
    full = np.correlate(s, s, "full")[len(s) - 1:]
    a = full[:MAXLAG + 1]
    return a / (a[0] + 1e-12)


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
    for i in range(1 + max(0, (len(sig) - 400)) // 160):
        w = sig[i * 160:i * 160 + 400].astype(np.float64) * np.hamming(400)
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


def pca_scores(X, k):
    Xc = X - X.mean(0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return (Xc @ Vt.T)[:, :k], (S ** 2) / (len(X) - 1)


def r2_decode(target, feats):
    m = np.isfinite(target)
    if m.sum() < 8 or np.std(target[m]) < 1e-9:
        return np.nan
    y = target[m]; X = feats[m]
    X = np.hstack([X, np.ones((len(X), 1))])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    ss = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - pred) ** 2) / (ss + 1e-12))


def best_axis_corr(scores, target, npc):
    m = np.isfinite(target)
    best = 0.0; which = -1
    for i in range(npc):
        if np.std(scores[m, i]) < 1e-9 or np.std(target[m]) < 1e-9:
            continue
        c = abs(np.corrcoef(scores[m, i], target[m])[0, 1])
        if c > best:
            best, which = c, i
    return best, which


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
    for c in clips:
        c["F1"], c["F2"], c["F3"] = probe_formants(c["sig"])
        c["f0"] = probe_f0(c["sig"])
    phys = {"F0": np.array([c["f0"] for c in clips]),
            "F1": np.array([c["F1"] for c in clips]),
            "F2": np.array([c["F2"] for c in clips]),
            "F3": np.array([c["F3"] for c in clips]),
            "dur": np.array([c["dur"] for c in clips]),
            "energy": np.array([c["energy"] for c in clips])}

    Xspec = np.array([log_power_spectrum(c["sig"]) for c in clips])
    Xspec = (Xspec - Xspec.mean(0)) / (Xspec.std(0) + 1e-9)
    K = 10
    Sspec, _ = pca_scores(Xspec, K)

    log("=" * 86)
    log("IS EACH STATE VARIABLE PRESENT+DECODABLE, AND DOES THE SOURCE EMERGE MODEL-FREE?")
    log(f"{len(clips)} clips; top-{K} unsupervised spectral PCs.")
    log("=" * 86)

    log(f"\n1. PRESENCE via linear DECODE from the discovered SPECTRAL manifold (unsupervised axes):")
    log(f"   {'variable':9}{'best single-axis |r|':>22}{'multi-PC decode R^2':>22}")
    for name, t in phys.items():
        r, w = best_axis_corr(Sspec, t, K)
        r2 = r2_decode(t, Sspec)
        log(f"   {name:9}{r:>15.2f} (PC{w+1}){r2:>22.2f}")
    log("   single-|r| = does it fall on ONE emergent axis; R^2 = is it PRESENT anywhere in the sound's")
    log("   own coordinates (distributed/nonlinear ok). High R^2 + low |r| = present but not axis-aligned.")

    # ── 2. model-free periodicity view: discover on the raw autocorrelation ─────────────────
    Xacf = np.array([acf(c["sig"]) for c in clips])
    Xacf = (Xacf - Xacf.mean(0)) / (Xacf.std(0) + 1e-9)
    Sacf, lam = pca_scores(Xacf, K)
    log(f"\n2. MODEL-FREE PERIODICITY VIEW -- discover on the raw waveform AUTOCORRELATION ({MAXLAG} lags):")
    rF0, wF0 = best_axis_corr(Sacf, phys["F0"], K)
    r2F0 = r2_decode(phys["F0"], Sacf)
    log(f"   F0 vs ACF axes: best single-axis |r| = {rF0:.2f} (PC{wF0+1}) ; multi-PC decode R^2 = {r2F0:.2f}")
    log(f"   (F2 for contrast on ACF: |r| = {best_axis_corr(Sacf, phys['F2'], K)[0]:.2f})")
    log("   => if F0 aligns with an ACF axis, the SOURCE variable IS discoverable from the sound -- it")
    log("      just needs the periodicity-revealing (still model-free) chart, not the spectral one.")

    log("\n" + "=" * 86)
    log("READ THE NUMBERS. Expected honest picture: FILTER variables (formants) + loudness are")
    log("axis-aligned AND decodable from the raw SPECTRUM; PITCH is weakly axis-aligned in the spectrum")
    log("(nonlinear comb-shift) but should be PRESENT (decode R^2) and should EMERGE as an axis in the")
    log("model-free AUTOCORRELATION view. Conclusion for the discovery question: the physical state")
    log("variables ARE discoverable from the sound itself -- but no single unsupervised chart reveals")
    log("ALL of them; source and filter surface in different model-free representations of the same wave.")
    log("Caveats: 1 speaker, n=%d, linear methods, |FFT|^2 drops phase -> directional, not field-grade." % len(clips))
    log("=" * 86)
    _out.close()


if __name__ == "__main__":
    main()
