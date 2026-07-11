#!/usr/bin/env python
r"""EXP-25 TKEO (Teager-Kaiser) instantaneous voicing operator for J/K -- no window-integration trap.
Psi(x[n]) = x[n]^2 - x[n+1]x[n-1]. Voiced /dZ/ (J) = smooth positive Psi; voiceless burst /k/ (K) = erratic Psi.
Feature = coefficient of variation CV = std(Psi)/|mean(Psi)| over the ONSET (gain-invariant). Compare to the
best prior voicing feature (raw-autocorr DeltaR = 11/14). Pure DSP, READ-ONLY. Prints + writes exp25_summary.txt.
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


def tkeo(x):
    return x[1:-1] ** 2 - x[2:] * x[:-2]


def feats(x):
    x = trim(x); n = len(x)
    win30 = x[:min(len(x), 480)]           # first 30 ms (the burst region)
    win25 = x[:max(2, int(0.25 * n))]      # first 25%
    out = {}
    for nm, w in (("30ms", win30), ("25pct", win25)):
        p = tkeo(w)
        cv = float(np.std(p) / (abs(np.mean(p)) + 1e-12))
        out["cv_" + nm] = cv
        out["logvar_" + nm] = float(np.log(np.var(p) + 1e-12))
    return out


def auc(a, b):
    return float(np.mean([1.0 if x > y else 0.0 for x in a for y in b])) if a and b else 0.5


def main():
    clips = []
    for L in ("j", "k"):
        for p in sorted((ROOT / "eval" / "jk_raw" / L).glob("*.npy")):
            clips.append((L, feats(np.load(p).astype("float32"))))
    keys = list(clips[0][1].keys())
    line("EXP-25  TKEO instantaneous voicing (J/K, n=%d).  Best prior voicing feature = 11/14 (raw-autocorr DeltaR)"
         % len(clips))
    line("  feature          AUC(K>J)  |sep|   2wayLOO")
    for k in keys:
        j = [f[k] for L, f in clips if L == "j"]; kk = [f[k] for L, f in clips if L == "k"]
        au = auc(kk, j)   # expect K > J (more erratic) -> AUC high
        correct = 0
        vals = [(L, f[k]) for L, f in clips]
        for i, (L, v) in enumerate(vals):
            nn = min((o for m, o in enumerate(vals) if m != i), key=lambda o: abs(o[1] - v))
            correct += nn[0] == L
        line("  %-14s   %.2f      %.2f    %d/14" % (k, au, abs(au - 0.5), correct))
    # means for the CV features (physical claim: K erratic > J smooth)
    for k in ("cv_30ms", "cv_25pct"):
        j = np.mean([f[k] for L, f in clips if L == "j"]); kk = np.mean([f[k] for L, f in clips if L == "k"])
        line("  %s means: J=%.2f  K=%.2f  (physical claim K>J: %s)" % (k, j, kk, "holds" if kk > j else "FAILS"))
    (ROOT / "research" / "functionals" / "exp25_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
