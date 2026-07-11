#!/usr/bin/env python
r"""EXP-20b fix the NCCF window mismatch: asymmetric windows (SHORT onset to catch the ~20ms burst, LONG nucleus
for reliable F0) + MIN over onset windows (least-voiced moment = K's burst; J has none). Compare variants on J/K.
Keeps NCCF's gain-invariance while restoring onset resolution. Pure DSP. READ-ONLY. Prints + writes txt.
"""
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
SR = 16000
TMIN, TMAX = SR // 400, SR // 50
OUT = []


def line(s):
    OUT.append(s); print(s)


def trim(x):
    thr = 0.05 * np.abs(x).max(); idx = np.where(np.abs(x) > thr)[0]
    return x[idx[0]:idx[-1] + 1] if len(idx) > 10 else x


def nccf_window(w):
    w = w - w.mean(); tmax = min(TMAX, len(w) - 1); best = 0.0
    for tau in range(TMIN, tmax + 1):
        a = w[:len(w) - tau]; b = w[tau:]
        na = float(np.dot(a, a)); nb = float(np.dot(b, b))
        if na <= 1e-9 or nb <= 1e-9:
            continue
        r = float(np.dot(a, b)) / np.sqrt(na * nb)
        if r > best:
            best = r
    return best


def region(seg, win, agg):
    if len(seg) < win:
        return nccf_window(seg) if len(seg) >= 2 * TMIN else 0.0
    vals = [nccf_window(seg[i:i + win]) for i in range(0, len(seg) - win + 1, win // 3)]
    if not vals:
        return 0.0
    return float(np.min(vals)) if agg == "min" else float(np.mean(vals))


def auc(a, b):
    return float(np.mean([1.0 if x > y else 0.0 for x in a for y in b])) if a and b else 0.5


def main():
    raw = [(L, trim(np.load(p).astype("float32")))
           for L in ("j", "k") for p in sorted((ROOT / "eval" / "jk_raw" / L).glob("*.npy"))]

    def feat(fn):
        return [(L, fn(x)) for L, x in raw]

    def onset(x):
        n = len(x); return x[:max(2 * TMIN, int(0.25 * n))]

    def nucleus(x):
        n = len(x); return x[int(0.33 * n):int(0.66 * n)]

    variants = {
        "sym-long (960/960 mean)":  lambda x: region(nucleus(x), 960, "mean") - region(onset(x), 960, "mean"),
        "sym-short (320/320 mean)": lambda x: region(nucleus(x), 320, "mean") - region(onset(x), 320, "mean"),
        "asym (nuc960 - on320 mean)": lambda x: region(nucleus(x), 960, "mean") - region(onset(x), 320, "mean"),
        "asym-MIN (nuc960 - on320 min)": lambda x: region(nucleus(x), 960, "mean") - region(onset(x), 320, "min"),
    }
    line("EXP-20b  asymmetric-window NCCF DeltaR on J/K (n=%d)  [old raw-autocorr baseline = 11/14]" % len(raw))
    for name, fn in variants.items():
        vals = feat(fn)
        j = [v for L, v in vals if L == "j"]; k = [v for L, v in vals if L == "k"]
        au = auc(j, k)
        correct = 0
        for i, (L, v) in enumerate(vals):
            nn = min((o for kk, o in enumerate(vals) if kk != i), key=lambda o: abs(o[1] - v))
            correct += nn[0] == L
        line("  %-32s J=%+.3f K=%+.3f AUC=%.2f |sep|=%.2f 2wayLOO=%d/14 std=%.3f"
             % (name, np.mean(j), np.mean(k), au, abs(au - 0.5), correct, 0.5 * (np.std(j) + np.std(k))))
    (ROOT / "research" / "functionals" / "exp20b_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
