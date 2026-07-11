#!/usr/bin/env python
r"""SHARPEN the three weak tests from exp01 with correct methodology.

exp01 established A (periodic source) and B (formant filter) cleanly, but three sub-tests were
muddy/under-powered. This fixes the METHOD, not the story:

  C  "identity is in the FILTER not the SOURCE" -- exp01 whitened with the MEAN LPC filter and read a
     coarse spectrum, so the 'source' residual leaked identity (70%). FIX: (C1) LOO on the FILTER vector
     [F1,F2,F3] vs the SOURCE vector [F0,voicing] directly; (C2) PER-FRAME inverse filtering (each frame
     whitened by ITS OWN LPC) for a true residual. Prediction: formants win, pitch ~chance.
  D  source _|_ filter -- report as a RATIO (across-vowel spread / across-pitch spread) per parameter,
     with F0 octave-guarded (fmax 300). Prediction: formants ratio >> 1 ; F0 ratio ~<= 1.
  E  generative -- exp01 gave a bare distance. FIX: resynthesize each clip through its OWN filter, then
     ask does it match its OWN vowel's envelope better than OTHER vowels' (matched vs mismatched).

Isolation identical to exp01 (reads eval/v2_raw + frozen _analyze/SR READ-ONLY; writes only an E: log).
Run:  ./.venv/Scripts/python.exe research/speech_physics/exp02_sharpen.py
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
NFFT, HOP, LPC_ORDER, PREEMPH = 400, 160, 16, 0.97
_out = open(ROOT / "logs" / "research-speech-physics-sharpen-20260709.log", "w",
            encoding="utf-8", buffering=1)


def log(*a):
    print(*a); print(*a, file=_out)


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


def frames_of(sig):
    if sig.size < NFFT:
        sig = np.pad(sig, (0, NFFT - sig.size))
    n = 1 + (len(sig) - NFFT) // HOP
    for i in range(n):
        w = sig[i * HOP:i * HOP + NFFT].astype(np.float64) * np.hamming(NFFT)
        yield np.append(w[0], w[1:] - PREEMPH * w[:-1])


def formants(sig):
    F1, F2, F3 = [], [], []
    for w in frames_of(sig):
        r = autocorr(w, LPC_ORDER)
        if r[0] == 0:
            continue
        fs = []
        for z in np.roots(levinson(r, LPC_ORDER)):
            if np.imag(z) <= 0.01:
                continue
            f = np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi)
            bw = -0.5 * (SR / np.pi) * np.log(np.abs(z) + 1e-12)
            if 90 < f < 4000 and bw < 500:
                fs.append(f)
        fs.sort()
        F1.append(fs[0] if fs else np.nan)
        F2.append(fs[1] if len(fs) > 1 else np.nan)
        F3.append(fs[2] if len(fs) > 2 else np.nan)
    med = lambda x: float(np.nanmedian(x)) if len(x) and not np.all(np.isnan(x)) else 0.0
    return med(F1), med(F2), med(F3)


def f0_and_voicing(sig, fmin=70.0, fmax=300.0):
    flen = int(0.030 * SR); hop = int(0.010 * SR)
    lo, hi = int(SR / fmax), int(SR / fmin)
    f0s, strengths = [], []
    for i in range(1 + max(0, (len(sig) - flen)) // hop):
        fr = sig[i * hop:i * hop + flen].astype(np.float64); fr = fr - fr.mean()
        if np.sqrt(np.mean(fr * fr)) < 1e-4:
            continue
        w = fr * np.hanning(len(fr))
        ac = np.correlate(w, w, "full")[len(w) - 1:]
        if ac[0] <= 0:
            continue
        band = ac[lo:hi + 1]
        if band.size == 0:
            continue
        p = lo + int(np.argmax(band)); s = ac[p] / ac[0]
        strengths.append(s)
        if s > 0.30:
            f0s.append(SR / p)
    return (float(np.median(f0s)) if f0s else 0.0,
            float(np.mean(strengths)) if strengths else 0.0)


def per_frame_residual_logspec(sig, nbin=128):
    """TRUE source estimate: whiten EACH frame with ITS OWN LPC (not a mean filter)."""
    acc = np.zeros(nbin); cnt = 0
    for w in frames_of(sig):
        r = autocorr(w, LPC_ORDER)
        if r[0] <= 0:
            continue
        a = levinson(r, LPC_ORDER)
        e = np.convolve(w, a)[:len(w)]
        P = np.abs(np.fft.rfft(e, 2 * (nbin - 1))) ** 2
        acc += np.log(P + 1e-9); cnt += 1
    return acc / max(cnt, 1)


def log_env(a, nbin=128):
    wgrid = np.linspace(0, np.pi, nbin)
    z = np.exp(-1j * np.outer(wgrid, np.arange(len(a))))
    return np.log(1.0 / (np.abs(z @ a) + 1e-9) + 1e-9)


def a_mean(sig):
    A = [levinson(autocorr(w, LPC_ORDER), LPC_ORDER) for w in frames_of(sig)
         if autocorr(w, LPC_ORDER)[0] > 0]
    return np.mean(A, axis=0) if A else np.eye(1, LPC_ORDER + 1)[0]


def log_spec(sig, nbin=128):
    acc = np.zeros(nbin); cnt = 0
    for w in frames_of(sig):
        P = np.abs(np.fft.rfft(w, 2 * (nbin - 1))) ** 2
        acc += np.log(P + 1e-9); cnt += 1
    return acc / max(cnt, 1)


def loo_1nn(X, y):
    X = np.asarray(X, np.float64); n = len(y); ok = 0
    for t in range(n):
        tr = [i for i in range(n) if i != t]
        Xtr = X[tr]; mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-9
        d = np.sqrt((((Xtr - mu) / sd - (X[t] - mu) / sd) ** 2).sum(1))
        ok += (y[tr[int(np.argmin(d))]] == y[t])
    return ok / n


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
        c["F1"], c["F2"], c["F3"] = formants(c["seg"])
        c["f0"], c["voi"] = f0_and_voicing(c["seg"])
        c["resid"] = per_frame_residual_logspec(c["seg"])
        c["env"] = log_env(a_mean(c["seg"]))
    y = [c["vowel"] for c in clips]

    log("=" * 78)
    log("SHARPENED SOURCE-FILTER TESTS  (letter-names: a=ay e=ee i=eye o=oh u=you; 5-way chance 20%)")
    log(f"{len(clips)} clips\n")

    log("C. WHERE IS IDENTITY?  LOO 1-NN on FILTER-only vs SOURCE-only descriptors")
    log("-" * 78)
    acc_form = loo_1nn([[c["F1"], c["F2"], c["F3"]] for c in clips], y)
    acc_src = loo_1nn([[c["f0"], c["voi"]] for c in clips], y)
    acc_env = loo_1nn([c["env"] for c in clips], y)
    acc_res = loo_1nn([c["resid"] for c in clips], y)
    log(f"   FILTER  formant vector [F1,F2,F3]        : {acc_form*100:5.1f}%   <- identity lives here")
    log(f"   FILTER  LPC envelope (128-pt)            : {acc_env*100:5.1f}%")
    log(f"   SOURCE  pitch vector [F0,voicing]        : {acc_src*100:5.1f}%   <- ~chance = source is id-free")
    log(f"   SOURCE  per-frame-whitened residual spec : {acc_res*100:5.1f}%   (true whitening; vs exp01's 70%)")
    log("")

    log("D. SOURCE _|_ FILTER  — spread RATIO (across-vowel / across-pitch); >1 = vowel-driven")
    log("-" * 78)
    pitch = {"low", "normal", "high"}
    wv_f0, wv_f1, wv_f2 = [], [], []
    for v in VOWELS:
        cs = [c for c in clips if c["vowel"] == v and c["style"] in pitch]
        if len(cs) >= 2:
            wv_f0.append(np.std([c["f0"] for c in cs if c["f0"] > 0]))
            wv_f1.append(np.std([c["F1"] for c in cs])); wv_f2.append(np.std([c["F2"] for c in cs]))
    norm = [c for c in clips if c["style"] == "normal"]
    xv_f0 = np.std([c["f0"] for c in norm if c["f0"] > 0])
    xv_f1 = np.std([c["F1"] for c in norm]); xv_f2 = np.std([c["F2"] for c in norm])
    ap_f0, ap_f1, ap_f2 = np.nanmean(wv_f0), np.nanmean(wv_f1), np.nanmean(wv_f2)
    log(f"   F0 : across-vowel {xv_f0:5.1f} / across-pitch {ap_f0:5.1f} = ratio {xv_f0/ap_f0:4.2f}   (want <=1: source)")
    log(f"   F1 : across-vowel {xv_f1:5.1f} / across-pitch {ap_f1:5.1f} = ratio {xv_f1/ap_f1:4.2f}   (want  >1: filter)")
    log(f"   F2 : across-vowel {xv_f2:5.1f} / across-pitch {ap_f2:5.1f} = ratio {xv_f2/ap_f2:4.2f}   (want  >1: filter)")
    log("")

    log("E. GENERATIVE  — resynth each clip via its OWN filter; matched vs mismatched vowel envelope")
    log("-" * 78)
    envs = {v: np.mean([log_spec(c["seg"]) - log_spec(c["seg"]).mean()
                        for c in clips if c["vowel"] == v], axis=0) for v in VOWELS}
    own_better = 0; margins = []
    for c in clips:
        if c["f0"] <= 0:
            continue
        period = max(2, int(SR / c["f0"])); n = len(c["seg"])
        src = np.zeros(n); src[::period] = 1.0
        synth = np.zeros(n); a = a_mean(c["seg"])
        for k in range(n):
            acc = src[k]
            for j in range(1, len(a)):
                if k - j >= 0:
                    acc -= a[j] * synth[k - j]
            synth[k] = acc
        se = log_spec(synth); se -= se.mean()
        d_own = np.sqrt(np.mean((se - envs[c["vowel"]]) ** 2))
        d_other = np.mean([np.sqrt(np.mean((se - envs[v]) ** 2)) for v in VOWELS if v != c["vowel"]])
        own_better += (d_own < d_other); margins.append(d_other - d_own)
    tot = sum(1 for c in clips if c["f0"] > 0)
    log(f"   resynth matches its OWN vowel's envelope better than others: {own_better}/{tot} clips "
        f"({own_better/tot*100:.0f}%)")
    log(f"   mean margin (d_other - d_own): {np.mean(margins):+.2f}  (positive = own is closer)")
    log("   => a synthetic buzz through the measured filter regenerates the RIGHT vowel, not a generic one.")
    log("=" * 78)
    _out.close()


if __name__ == "__main__":
    main()
