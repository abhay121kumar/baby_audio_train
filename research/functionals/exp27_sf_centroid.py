#!/usr/bin/env python
r"""EXP-27 S/F spectral-centroid (frication) test + atlas row. "es"/"ef" = vowel + CODA fricative, so the
frication phase is the CODA (last third). /s/ sibilant -> energy >4kHz -> HIGH centroid; /f/ flat/broadband -> LOW.
Test: does coda centroid M1 separate S/F (where MFCC multi-class = 43%)? Plus the full observable panel -> S/F
atlas row. Pure DSP, READ-ONLY. Prints + writes exp27_summary.txt.
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "functionals"))
from exp22_atlas import observe  # noqa: E402

SR = 16000
OUT = []


def line(s):
    OUT.append(s); print(s)


def trim(x):
    thr = 0.05 * np.abs(x).max(); idx = np.where(np.abs(x) > thr)[0]
    return x[idx[0]:idx[-1] + 1] if len(idx) > 10 else x


def centroid(seg):
    if len(seg) < 32:
        return 0.0
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    fr = np.fft.rfftfreq(len(seg), 1.0 / SR)
    return float(np.sum(fr * X) / (np.sum(X) + 1e-9))


def hf(seg):
    if len(seg) < 32:
        return 0.0
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    fr = np.fft.rfftfreq(len(seg), 1.0 / SR)
    return float(np.sum(X[fr > 4000]) / (np.sum(X) + 1e-9))


def auc(a, b):
    return float(np.mean([1.0 if x > y else 0.0 for x in a for y in b])) if a and b else 0.5


def loo(vals):
    c = 0
    for i, (L, v) in enumerate(vals):
        nn = min((o for m, o in enumerate(vals) if m != i), key=lambda o: abs(o[1] - v))
        c += nn[0] == L
    return c


def main():
    clips = []
    for L in ("s", "f"):
        for p in sorted((ROOT / "eval" / "sf_raw" / L).glob("*.npy")):
            x = trim(np.load(p).astype("float32")); n = len(x)
            coda = x[int(0.66 * n):]
            clips.append({"L": L, "cen_coda": centroid(coda), "hf_coda": hf(coda),
                          "cen_whole": centroid(x), "panel": observe(np.load(p).astype("float32"))})
    line("EXP-27  S/F frication centroid test (n=14). MFCC multi-class = 6/14 (43%).")
    line("  --- Test 3: coda (frication) spectral coordinates ---")
    for key in ("cen_coda", "hf_coda", "cen_whole"):
        s = [c[key] for c in clips if c["L"] == "s"]; f = [c[key] for c in clips if c["L"] == "f"]
        vals = [(c["L"], c[key]) for c in clips]
        line("  %-10s  S=%.0f F=%.0f  AUC(S>F)=%.2f  |sep|=%.2f  2wayLOO=%d/14"
             % (key, np.mean(s), np.mean(f), auc(s, f), abs(auc(s, f) - 0.5), loo(vals)))
    # S/F atlas row (full observable panel)
    line("\n  --- S/F ATLAS ROW (observable panel, |AUC-0.5|) ---")
    cols = list(clips[0]["panel"].keys())
    row = {}
    for c in cols:
        s = [cl["panel"][c] for cl in clips if cl["L"] == "s"]; f = [cl["panel"][c] for cl in clips if cl["L"] == "f"]
        row[c] = abs(auc(s, f) - 0.5)
    line("  " + " ".join("%s=%.2f" % (c, row[c]) for c in cols))
    top = sorted(row, key=lambda c: -row[c])[:3]
    line("  panel dominant: " + ", ".join("%s %.2f" % (c, row[c]) for c in top))
    line("  (note: observe() uses onset/nucleus regions; S/F frication is the CODA -> coda centroid above is the"
         " targeted coordinate the panel's onset/nucleus regions miss.)")
    (ROOT / "research" / "functionals" / "exp27_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
