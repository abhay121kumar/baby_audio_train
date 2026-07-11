#!/usr/bin/env python
r"""PROBE: is audio-only production inversion ill-posed? (tests my own claim, not atlas-mining)
The classical production model = SOURCE-FILTER (LPC): recover the vocal-tract filter (poles=formants) + the source
(residual). Two measurements on our raw audio:
  A) FILTER recoverability: are formants F1/F2/F3 STABLE across LPC model order (well-posed) or do they JUMP
     (ill-posed / model-dependent)? Vowel nuclei.
  B) SOURCE recoverability: does the LPC residual (inverse-filtered source) separate voiced J from voiceless K?
Pure numpy LPC (Levinson-Durbin). READ-ONLY. Prints + writes probe_prod_summary.txt.
"""
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
SR = 16000
OUT = []


def line(s):
    OUT.append(s); print(s)


def trim(x):
    thr = 0.05 * np.abs(x).max(); idx = np.where(np.abs(x) > thr)[0]
    return x[idx[0]:idx[-1] + 1] if len(idx) > 10 else x


def lpc(frame, p):
    w = frame * np.hamming(len(frame))
    r = np.array([np.dot(w[:len(w) - k], w[k:]) for k in range(p + 1)])
    if r[0] <= 1e-9:
        return None
    a = np.zeros(p + 1); a[0] = 1.0; e = r[0]
    for i in range(1, p + 1):
        acc = r[i] + (np.dot(a[1:i], r[i - 1:0:-1]) if i > 1 else 0.0)
        k = -acc / e
        anew = a.copy()
        for j in range(1, i):
            anew[j] = a[j] + k * a[i - j]
        anew[i] = k
        a = anew; e *= (1 - k * k)
        if e <= 0:
            break
    return a


def formants(a):
    if a is None:
        return []
    roots = np.roots(a)
    fs = []
    for rt in roots:
        if np.imag(rt) <= 0:
            continue
        f = np.angle(rt) * SR / (2 * np.pi)
        bw = -SR / (2 * np.pi) * np.log(abs(rt) + 1e-12)
        if 90 < f < SR / 2 and bw < 500:
            fs.append(f)
    return sorted(fs)


def residual(frame, a):
    if a is None:
        return frame
    return np.convolve(frame, a)[:len(frame)]  # inverse filter -> source estimate


def periodicity(fr):
    f = fr - fr.mean(); e = float(np.dot(f, f))
    if e <= 1e-9:
        return 0.0
    return max((float(np.dot(f[:-l], f[l:])) / e for l in range(46, min(200, len(f)))), default=0.0)


def main():
    line("PROBE  audio-only production inversion (source-filter/LPC): recoverable vs ill-posed?")
    # ---- A: filter (formant) stability across LPC order ----
    line("\n A) FILTER recoverability: formant stability across LPC order (jump = ill-posed)")
    orders = [8, 10, 12, 14, 16, 18, 20]
    line("   vowel  F1(mean+-std over orders)   F2            F3")
    for L in ("a", "e", "i", "o", "u"):
        ps = sorted((ROOT / "eval" / "v2_raw" / L).glob("*_normal.npy"))
        if not ps:
            continue
        x = trim(np.load(ps[0]).astype("float32")); n = len(x)
        frame = x[n // 2 - 240:n // 2 + 240]           # ~30ms nucleus frame
        F = {1: [], 2: [], 3: []}
        for p in orders:
            fm = formants(lpc(frame, p))
            for idx in (1, 2, 3):
                if len(fm) >= idx:
                    F[idx].append(fm[idx - 1])
        def ms(v):
            return "%4.0f+-%3.0f" % (np.mean(v), np.std(v)) if v else "  n/a "
        line("   %s     %s        %s   %s" % (L.upper(), ms(F[1]), ms(F[2]), ms(F[3])))

    # ---- B: source (residual) recoverability: J voiced vs K voiceless ----
    line("\n B) SOURCE recoverability: LPC-residual periodicity, onset (J voiced vs K voiceless)")
    for L in ("j", "k"):
        vals = []
        for p in sorted((ROOT / "eval" / "jk_raw" / L).glob("*.npy")):
            x = trim(np.load(p).astype("float32")); n = len(x)
            onset = x[:max(480, int(0.25 * n))]
            res = residual(onset, lpc(onset, 12))
            vals.append(periodicity(res))
        line("   %s residual periodicity (source voicing): mean=%.2f" % (L.upper(), np.mean(vals)))

    line("\n INTERPRETATION: if F1/F2 are stable across order but F3/count jump, the coarse tract is recoverable but"
         " the full articulatory state is UNDER-DETERMINED (ill-posed) from audio. If residual periodicity separates"
         " J/K, the SOURCE is recoverable. Expected: source + coarse filter recoverable; full tract ill-posed ->"
         " a NEW SENSOR (direct articulation) is what the full generator law needs, not a new audio bit.")
    (ROOT / "research" / "functionals" / "probe_prod_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
