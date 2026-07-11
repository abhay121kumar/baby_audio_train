#!/usr/bin/env python
r"""EXP-22 GENERATOR COORDINATE ATLAS: sensitivity matrix dF/dtheta across a broad PHYSICAL-OPERATOR panel x
every wall family with raw audio. Cell = |AUC-0.5| = how much that operator separates that family (moves F's
left tail). Goal: a speech-physics atlas / map of which physical variable governs which distinction — NOT another
recognizer. Discipline: OBSERVATION level only (this dataset). Pure DSP, READ-ONLY. Prints + writes atlas.tsv.
Operators: periodicity(source), voicing-rise(source dyn), centroid(filter), centroid-rise(filter dyn),
HF-ratio(turbulence), ZCR(noisiness), energy-rise(amp dyn), duration(timing), F0(source freq), flux(transition),
lowhigh(resonance balance), centroid-nucleus(steady filter).
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
SR = 16000
OUT = []


def line(s):
    OUT.append(s); print(s)


def trim(x):
    thr = 0.05 * np.abs(x).max(); idx = np.where(np.abs(x) > thr)[0]
    return x[idx[0]:idx[-1] + 1] if len(idx) > 10 else x


def period(fr):
    f = fr - fr.mean(); e = float(np.dot(f, f))
    if e <= 1e-9:
        return 0.0
    return max((float(np.dot(f[:-l], f[l:])) / e for l in range(46, min(200, len(f)))), default=0.0)


def region_voi(seg):
    ps = [period(seg[i:i + 400]) for i in range(0, max(1, len(seg) - 400), 320)][:6]
    return float(np.mean(ps)) if ps else 0.0


def spec(seg):
    if len(seg) < 32:
        return None
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    fr = np.fft.rfftfreq(len(seg), 1.0 / SR)
    return X, fr


def centroid(seg):
    s = spec(seg)
    return float(np.sum(s[1] * s[0]) / (np.sum(s[0]) + 1e-9)) if s else 0.0


def hf_ratio(seg):
    s = spec(seg)
    if not s:
        return 0.0
    P = s[0] ** 2
    return float(np.sum(P[s[1] > 3000]) / (np.sum(P) + 1e-9))


def lowhigh(seg):
    s = spec(seg)
    if not s:
        return 0.0
    P = s[0] ** 2
    lo = np.sum(P[s[1] < 1000]); hi = np.sum(P[s[1] >= 1000])
    return float(lo / (hi + 1e-9))


def zcr(seg):
    return float(np.mean(np.abs(np.diff(np.sign(seg)))) / 2) if len(seg) > 1 else 0.0


def rms(seg):
    return float(np.sqrt(np.mean(seg ** 2) + 1e-12))


def flux(x):
    fl = 400; hop = 200; sp = []
    for i in range(0, max(1, len(x) - fl), hop):
        s = spec(x[i:i + fl])
        if s:
            v = s[0] / (np.sum(s[0]) + 1e-9); sp.append(v)
    if len(sp) < 2:
        return 0.0
    return float(np.mean([np.sqrt(np.sum((sp[k] - sp[k - 1]) ** 2)) for k in range(1, len(sp))]))


def f0(seg):
    f = seg - seg.mean(); e = float(np.dot(f, f))
    if e <= 1e-9:
        return 0.0
    best, blag = 0.0, 0
    for l in range(46, min(200, len(f))):
        r = float(np.dot(f[:-l], f[l:])) / e
        if r > best:
            best, blag = r, l
    return SR / blag if (best > 0.3 and blag) else 0.0


def observe(x):
    x = trim(x); n = len(x)
    on = x[:max(400, int(0.25 * n))]; nuc = x[int(0.33 * n):int(0.66 * n)]
    return {
        "voi_on": region_voi(on),
        "voi_rise": region_voi(nuc) - region_voi(on),
        "cen_on": centroid(on),
        "cen_rise": centroid(nuc) - centroid(on),
        "hf_on": hf_ratio(on),
        "zcr_on": zcr(on),
        "eng_rise": np.log(rms(nuc)) - np.log(rms(on)),
        "dur": n / SR,
        "f0_nuc": f0(nuc),
        "flux": flux(x),
        "lowhigh": lowhigh(nuc),
        "cen_nuc": centroid(nuc),
    }


def load(letter):
    for base in ("eval/jk_raw", "eval/v2_raw"):
        d = ROOT / base / letter
        if d.exists():
            return [observe(np.load(p).astype("float32")) for p in sorted(d.glob("*.npy"))]
    return []


def auc(a, b):
    return float(np.mean([1.0 if x > y else 0.0 for x in a for y in b])) if a and b else 0.5


def main():
    obs = {L: load(L) for L in ("j", "k", "y", "i", "a", "e", "o", "u", "w")}
    families = [("j", "k", "consonant"), ("y", "i", "glide"), ("w", "u", "glide"),
               ("a", "e", "vowel"), ("u", "o", "vowel"), ("a", "u", "vowel")]
    cols = list(observe(np.zeros(20000)).keys())
    line("EXP-22  GENERATOR COORDINATE ATLAS  (|AUC-0.5| = sensitivity of separation to each operator)")
    line("family(type)   " + " ".join("%-8s" % c[:8] for c in cols))
    atlas = {}
    for a, b, typ in families:
        if not obs[a] or not obs[b]:
            continue
        row = {}
        for c in cols:
            row[c] = abs(auc([o[c] for o in obs[a]], [o[c] for o in obs[b]]) - 0.5)
        atlas[(a, b)] = row
        line("%s/%s(%-9s " % (a.upper(), b.upper(), typ) + " ".join("%.2f    " % row[c] for c in cols))
    line("")
    for (a, b), row in atlas.items():
        top = sorted(row, key=lambda c: -row[c])[:2]
        line("  %s/%s dominant operators: %s (%.2f), %s (%.2f)"
             % (a.upper(), b.upper(), top[0], row[top[0]], top[1], row[top[1]]))
    # structure: mean sensitivity per operator by family-type
    line("\n  by family TYPE (mean |sensitivity| per operator):")
    for typ in ("consonant", "glide", "vowel"):
        fam = [(a, b) for a, b, t in families if t == typ and (a, b) in atlas]
        if not fam:
            continue
        means = {c: np.mean([atlas[f][c] for f in fam]) for c in cols}
        top = sorted(means, key=lambda c: -means[c])[:3]
        line("    %-9s top: %s" % (typ, ", ".join("%s %.2f" % (c, means[c]) for c in top)))
    with open(ROOT / "research" / "functionals" / "exp22_atlas.tsv", "w") as f:
        f.write("family\t" + "\t".join(cols) + "\n")
        for (a, b), row in atlas.items():
            f.write("%s/%s\t" % (a, b) + "\t".join("%.3f" % row[c] for c in cols) + "\n")
    (ROOT / "research" / "functionals" / "exp22_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
