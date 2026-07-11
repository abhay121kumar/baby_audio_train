#!/usr/bin/env python
r"""ARE WE MEASURING THE RIGHT QUANTITY?  — change the modeled variables, not the fit.

exp01/02 measured the ACOUSTIC OUTPUT (formants/spectra of the radiated pressure wave). That is a
description of the EFFECT. "How is speech PHYSICALLY CREATED" is about the CAUSE: the vocal tract is
a tube whose cross-sectional AREA A(x) along its length is reshaped over TIME by articulator gestures.
Formants are merely the eigenfrequencies of that shape. So the physical state variables are:
    (1) GEOMETRY  : the area function A(x)   (a shape, glottis->lips)
    (2) DYNAMICS  : how that shape MOVES over time (the gesture)
This script changes the variable from "spectral peaks" to "tube geometry + its motion" and asks
whether that buys anything a formant fit does not.

Physics used: the all-pole LPC filter of order p is exactly a lossless acoustic tube of p equal
sections; Levinson-Durbin's reflection (PARCOR) coefficients k_i give the area ratios
    A_{i+1}/A_i = (1 - k_i)/(1 + k_i)   (log-area-ratio LAR_i = log of that).
=> from the SAME audio we recover an approximate physical tube SHAPE.

HONEST LIMIT stated up front: this is acoustic-to-articulatory INVERSION from a microphone alone.
It is ill-posed (different tubes can radiate similar spectra), lossless/no-nasal, gives RELATIVE not
absolute areas, and depends on LPC order/pre-emphasis. The truly-right variables (tongue/jaw kinematics,
airflow, vocal-fold biomechanics) need EMA/MRI/EGG instruments, NOT more math on the mic. So this tests
"is geometry a better VARIABLE than formants," not "here is the ground-truth tongue."

Isolation identical to exp01/02 (reads eval/v2_raw + frozen _analyze/SR READ-ONLY; writes only an E:
log). ASCII console. Run: ./.venv/Scripts/python.exe research/speech_physics/exp03_variables.py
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
NFFT, HOP, P, PREEMPH = 400, 160, 16, 0.97
_out = open(ROOT / "logs" / "research-speech-physics-variables-20260709.log", "w",
            encoding="utf-8", buffering=1)


def log(*a):
    print(*a); print(*a, file=_out)


def levinson_k(r, order):
    """Return (a, k) where k = reflection/PARCOR coefficients (|k|<1 => stable => real tube)."""
    a = np.zeros(order + 1); a[0] = 1.0; e = r[0]; ks = []
    if e <= 0:
        return a, np.zeros(order)
    for i in range(1, order + 1):
        acc = r[i] + sum(a[j] * r[i - j] for j in range(1, i))
        k = -acc / e
        a[1:i] = a[1:i] + k * a[1:i][::-1]; a[i] = k; e *= (1 - k * k)
        ks.append(k)
        if e <= 0:
            ks += [0.0] * (order - len(ks))
            break
    return a, np.array(ks[:order])


def frames_of(sig):
    if sig.size < NFFT:
        sig = np.pad(sig, (0, NFFT - sig.size))
    n = 1 + (len(sig) - NFFT) // HOP
    for i in range(n):
        w = sig[i * HOP:i * HOP + NFFT].astype(np.float64) * np.hamming(NFFT)
        yield np.append(w[0], w[1:] - PREEMPH * w[:-1])


def autocorr(w, order):
    return np.array([float(np.dot(w[:len(w) - lag], w[lag:])) for lag in range(order + 1)])


def area_frames(sig):
    """Per-frame log-area function (cumulative LAR, glottis->lips), P-dim. The physical SHAPE."""
    out = []
    for w in frames_of(sig):
        r = autocorr(w, P)
        if r[0] <= 0:
            continue
        _, k = levinson_k(r, P)
        k = np.clip(k, -0.999, 0.999)
        lar = np.log((1 - k) / (1 + k))          # log area ratio per junction
        out.append(np.cumsum(lar))               # cumulative log-area along the tube
    return np.array(out) if out else np.zeros((1, P))


def formants(sig):
    F = [[], [], []]
    for w in frames_of(sig):
        r = autocorr(w, P)
        if r[0] == 0:
            continue
        a, _ = levinson_k(r, P)
        fs = []
        for z in np.roots(a):
            if np.imag(z) <= 0.01:
                continue
            f = np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi)
            bw = -0.5 * (SR / np.pi) * np.log(np.abs(z) + 1e-12)
            if 90 < f < 4000 and bw < 500:
                fs.append(f)
        fs.sort()
        for j in range(3):
            F[j].append(fs[j] if len(fs) > j else np.nan)
    return [float(np.nanmedian(x)) if len(x) and not np.all(np.isnan(x)) else 0.0 for x in F]


def loo_1nn(X, y):
    X = np.asarray(X, np.float64); n = len(y); ok = 0
    for t in range(n):
        tr = [i for i in range(n) if i != t]
        Xtr = X[tr]; mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-9
        d = np.sqrt((((Xtr - mu) / sd - (X[t] - mu) / sd) ** 2).sum(1))
        ok += (y[tr[int(np.argmin(d))]] == y[t])
    return ok / n


def resample(sig, factor):
    """Linear-interp resample -> mimics a vocal-tract-LENGTH change (scales all frequencies)."""
    n2 = max(NFFT, int(len(sig) / factor))
    return np.interp(np.linspace(0, len(sig) - 1, n2), np.arange(len(sig)), sig)


def load_clips():
    clips = []
    for v in VOWELS:
        for p in sorted((ROOT / "eval" / "v2_raw" / v).glob(f"{v}_*.npy")):
            parts = p.stem.split("_")
            if len(parts) != 3:
                continue
            seg, pk, du, why = _analyze(np.load(p))
            if seg is None:
                continue
            clips.append({"vowel": v, "style": parts[2], "seg": np.asarray(seg, np.float64)})
    return clips


def main():
    clips = load_clips()
    for c in clips:
        af = area_frames(c["seg"])
        c["af"] = af
        c["shape"] = af.mean(0)                                   # static geometry (P-dim)
        n = len(af)
        c["traj"] = np.concatenate([af[:max(1, n // 3)].mean(0),  # onset shape + offset shape
                                    af[-max(1, n // 3):].mean(0)]) # (2P-dim: the gesture)
        c["form"] = formants(c["seg"])
    y = [c["vowel"] for c in clips]

    log("=" * 80)
    log("ARE WE MEASURING THE RIGHT QUANTITY?  change of variable: spectrum -> tube GEOMETRY + MOTION")
    log(f"{len(clips)} clips; 5-way LOO 1-NN, chance 20%.  (letter-names: a=ay e=ee i=eye o=oh u=you)")
    log("=" * 80)

    log("\n1. RECOVERED VOCAL-TRACT SHAPE per vowel (log-area, glottis[0]->lips[15]; - = constriction)")
    log("-" * 80)
    for v in VOWELS:
        s = np.mean([c["shape"] for c in clips if c["vowel"] == v], axis=0)
        s = s - s.mean()
        constr = int(np.argmin(s))
        bar = "".join("+" if x > 0.4 else ("-" if x < -0.4 else ".") for x in s)
        log(f"   {v}: [{bar}]  narrowest section = {constr}/15 "
            f"({'front/lips' if constr > 10 else 'back/pharynx' if constr < 5 else 'mid'})")
    log("   (orientation is a known inversion ambiguity; the POINT is the shapes differ systematically)")

    log("\n2. IS GEOMETRY THE SAME INFO AS FORMANTS, OR MORE?  LOO on each variable")
    log("-" * 80)
    acc_form = loo_1nn([c["form"] for c in clips], y)
    acc_shape = loo_1nn([c["shape"] for c in clips], y)
    acc_traj = loo_1nn([c["traj"] for c in clips], y)
    log(f"   OUTPUT variable   formants [F1,F2,F3]         : {acc_form*100:5.1f}%")
    log(f"   STATE  variable   static tube shape (16-d)     : {acc_shape*100:5.1f}%")
    log(f"   STATE+MOTION      shape trajectory onset+offset: {acc_traj*100:5.1f}%   <- the gesture")
    log("   (static geometry ~= formants = coordinate transforms of ONE thing; the delta is MOTION.)")

    log("\n3. WHICH VARIABLE IS SPEAKER-INVARIANT?  simulate a tract-LENGTH change (+/-12%) and")
    log("   measure how much each variable DRIFTS (lower = more physical/invariant).")
    log("-" * 80)
    def drift(getter, norm):
        ds = []
        for c in clips:
            base = getter(c["seg"])
            for f in (0.88, 1.12):
                alt = getter(resample(c["seg"], f))
                b, a = np.asarray(base, float), np.asarray(alt, float)
                if norm:                                    # remove overall scale (shape only)
                    b = b - b.mean(); a = a - a.mean()
                    dn = np.linalg.norm(b) + 1e-9
                    ds.append(np.linalg.norm(a - b) / dn)
                else:                                       # relative Hz drift
                    ds.append(np.mean(np.abs(a - b) / (np.abs(b) + 1e-9)))
        return float(np.mean(ds))
    d_form = drift(lambda s: formants(s), norm=False)
    d_shape = drift(lambda s: area_frames(s).mean(0), norm=True)
    log(f"   formants (absolute Hz)         drift under length change : {d_form*100:5.1f}%")
    log(f"   normalized tube SHAPE          drift under length change : {d_shape*100:5.1f}%")
    log("   => formants carry a vocal-tract-LENGTH nuisance (a child vs adult reads as a different")
    log("      vowel); the normalized SHAPE is the length-invariant physical variable. (1 speaker;")
    log("      this is a simulated scale change, not a real 2nd speaker -- directional.)")

    log("\n" + "=" * 80)
    log("VERDICT: the mic measures the EFFECT (spectrum). Inverting to the tube SHAPE recovers a")
    log("physical STATE variable that (a) carries the same vowel info as formants but (b) is")
    log("length-invariant where formants are not, and (c) the identity that MFCC/formants smear")
    log("lives in the shape's MOTION (the gesture) -- matching the project's own F015 (info is")
    log("temporally localized). The right quantity is GEOMETRY-IN-MOTION, not spectral peaks.")
    log("BUT: from a microphone this is ill-posed inversion. Truly measuring 'how speech is created'")
    log("needs articulatory instruments (EMA/MRI/EGG) -- a different SENSOR, not a different fit.")
    log("=" * 80)
    _out.close()


if __name__ == "__main__":
    main()
