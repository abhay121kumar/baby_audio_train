#!/usr/bin/env python
r"""EXP-20 harden the voicing feature with a PROPER NCCF (normalized cross-correlation, bounded [-1,1],
gain-invariant by construction) + adequate window (W>=60ms for low F0). Compare NCCF-DeltaR vs the old
raw-autocorr-DeltaR (EXP-16) on J/K: separation AUC, 2-way LOO, and within-class stability. Pure DSP.
READ-ONLY. Prints + writes exp20_summary.txt.
"""
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
SR = 16000
TMIN, TMAX = SR // 400, SR // 50   # 40..320 samples = 400..50 Hz
WIN = 960                           # ~60 ms >= 3*TMAX
HOP = 320
OUT = []


def line(s):
    OUT.append(s); print(s)


def trim(x):
    thr = 0.05 * np.abs(x).max(); idx = np.where(np.abs(x) > thr)[0]
    return x[idx[0]:idx[-1] + 1] if len(idx) > 10 else x


def nccf_window(w):
    w = w - w.mean()
    tmax = min(TMAX, len(w) - 1)
    best = 0.0
    for tau in range(TMIN, tmax + 1):
        a = w[:len(w) - tau]; b = w[tau:]
        na = float(np.dot(a, a)); nb = float(np.dot(b, b))
        if na <= 1e-9 or nb <= 1e-9:
            continue
        r = float(np.dot(a, b)) / np.sqrt(na * nb)   # NCCF in [-1,1]
        if r > best:
            best = r
    return best


def region_nccf(seg):
    if len(seg) < WIN:
        return nccf_window(seg) if len(seg) >= 2 * TMIN else 0.0
    vals = [nccf_window(seg[i:i + WIN]) for i in range(0, len(seg) - WIN + 1, HOP)]
    return float(np.mean(vals)) if vals else 0.0


# --- old raw-autocorr (EXP-16) for comparison ---
def old_period(fr):
    f = fr - fr.mean(); e = float(np.dot(f, f))
    if e <= 1e-9:
        return 0.0
    return max((float(np.dot(f[:-l], f[l:])) / e for l in range(46, min(200, len(f)))), default=0.0)


def old_region(seg):
    ps = [old_period(seg[i:i + 400]) for i in range(0, max(1, len(seg) - 400), 160)]
    return float(np.mean(ps)) if ps else 0.0


def auc(a, b):
    return float(np.mean([1.0 if x > y else 0.0 for x in a for y in b])) if a and b else 0.5


def main():
    clips = []
    for L in ("j", "k"):
        for p in sorted((ROOT / "eval" / "jk_raw" / L).glob("*.npy")):
            x = trim(np.load(p).astype("float32")); n = len(x)
            on = x[:max(2 * TMIN, int(0.25 * n))]; nuc = x[int(0.33 * n):int(0.66 * n)]
            clips.append({"L": L,
                          "nccf_rise": region_nccf(nuc) - region_nccf(on),
                          "old_rise": old_region(nuc) - old_region(on),
                          "nccf_on": region_nccf(on)})
    line("EXP-20  NCCF voicing vs old raw-autocorr (J/K, n=%d)" % len(clips))
    for key, desc in [("old_rise", "OLD raw-autocorr DeltaR"), ("nccf_rise", "NEW NCCF DeltaR"),
                      ("nccf_on", "NCCF onset voicing")]:
        j = [c[key] for c in clips if c["L"] == "j"]; k = [c[key] for c in clips if c["L"] == "k"]
        au = auc(j, k)
        # 2-way LOO 1-NN on this scalar
        correct = 0
        for i, c in enumerate(clips):
            nn = min((o for kk, o in enumerate(clips) if kk != i), key=lambda o: abs(o[key] - c[key]))
            correct += nn["L"] == c["L"]
        # within-class stability = pooled std / range (lower=more stable)
        stab = 0.5 * (np.std(j) + np.std(k))
        line("  %-24s J=%+.3f K=%+.3f  AUC(J>K)=%.2f  |sep|=%.2f  2wayLOO=%d/14  within-std=%.3f"
             % (desc, np.mean(j), np.mean(k), au, abs(au - 0.5), correct, stab))
    (ROOT / "research" / "functionals" / "exp20_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
