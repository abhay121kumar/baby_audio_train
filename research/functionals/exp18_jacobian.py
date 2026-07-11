#!/usr/bin/env python
r"""EXP-18 SENSITIVITY / JACOBIAN of the generator law: for each PHYSICAL observable theta_i, how much does it
separate each wall family? (= how much it moves the between/within left tail). Empirical, no model fitting.
Panel (pure DSP from raw): voicing(onset), voicing-rise, ZCR, spectral-centroid, centroid-rise, HF-ratio,
energy-rise, duration, F0. Per family (J/K from jk_raw, Y/I from v2_raw) report separation AUC = |sensitivity|.
Tests the multi-coordinate hypothesis: does each family respond to a DIFFERENT coordinate? Prints + writes txt.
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


def periodicity(fr):
    f = fr - fr.mean(); e = float(np.dot(f, f))
    if e <= 1e-9:
        return 0.0, 0
    best, blag = 0.0, 0
    for l in range(46, min(200, len(f))):
        r = float(np.dot(f[:-l], f[l:])) / e
        if r > best:
            best, blag = r, l
    return best, blag


def region_voi(seg):
    ps = [periodicity(seg[i:i + 400])[0] for i in range(0, max(1, len(seg) - 400), 160)]
    return float(np.mean(ps)) if ps else 0.0


def centroid(seg):
    if len(seg) < 32:
        return 0.0
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    fr = np.fft.rfftfreq(len(seg), 1.0 / SR)
    return float(np.sum(fr * X) / (np.sum(X) + 1e-9))


def hf_ratio(seg):
    if len(seg) < 32:
        return 0.0
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    fr = np.fft.rfftfreq(len(seg), 1.0 / SR)
    return float(np.sum(X[fr > 3000]) / (np.sum(X) + 1e-9))


def zcr(seg):
    return float(np.mean(np.abs(np.diff(np.sign(seg)))) / 2) if len(seg) > 1 else 0.0


def rms(seg):
    return float(np.sqrt(np.mean(seg ** 2) + 1e-12))


def obs(x):
    x = trim(x); n = len(x)
    on = x[:max(400, int(0.25 * n))]; nuc = x[int(0.33 * n):int(0.66 * n)]
    p, lag = periodicity(nuc)
    return {
        "voi_on": region_voi(on),
        "voi_rise": region_voi(nuc) - region_voi(on),
        "zcr_on": zcr(on),
        "cen_on": centroid(on),
        "cen_rise": centroid(nuc) - centroid(on),
        "hf_on": hf_on if (hf_on := hf_ratio(on)) else 0.0,
        "eng_rise": np.log(rms(nuc)) - np.log(rms(on)),
        "dur": n / SR,
        "f0_nuc": SR / lag if (p > 0.3 and lag) else 0.0,
    }


def auc(a, b):  # P(a-sample > b-sample)
    if not a or not b:
        return 0.5
    return float(np.mean([1.0 if x > y else 0.0 for x in a for y in b]))


def family(rawdir, c1, c2, name):
    clips = []
    for L in (c1, c2):
        for p in sorted((ROOT / rawdir / L).glob("*.npy")):
            clips.append((L, obs(np.load(p).astype("float32"))))
    keys = list(clips[0][1].keys())
    line("\n=== %s (%s vs %s, n=%d) — sensitivity of separation to each physical coordinate ===" %
         (name, c1.upper(), c2.upper(), len(clips)))
    line("  observable      AUC(%s>%s)   |sensitivity|" % (c1.upper(), c2.upper()))
    rows = []
    for k in keys:
        a = [o[k] for L, o in clips if L == c1]
        b = [o[k] for L, o in clips if L == c2]
        au = auc(a, b)
        rows.append((k, au, abs(au - 0.5)))
    for k, au, s in sorted(rows, key=lambda r: -r[2]):
        line("  %-12s   %.2f          %.2f" % (k, au, s))
    top = max(rows, key=lambda r: r[2])
    line("  -> dominant coordinate for %s = %s (|sensitivity| %.2f)" % (name, top[0], top[2]))


def main():
    line("EXP-18  JACOBIAN: physical-coordinate sensitivity per wall family (empirical, raw DSP)")
    family("eval/jk_raw", "j", "k", "J/K")
    family("eval/v2_raw", "y", "i", "Y/I")
    line("\nMulti-coordinate hypothesis: if J/K and Y/I have DIFFERENT dominant coordinates -> theta is multi-dim,"
         " each family probes different physics (not one magic feature).")
    (ROOT / "research" / "functionals" / "exp18_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
