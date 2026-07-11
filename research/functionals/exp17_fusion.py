#!/usr/bin/env python
r"""EXP-17 FUSION: does MFCC-DTW + voicing beat MFCC alone on J/K? (existing data, no new capture)
Per raw benchmark clip: MFCC dist to J/K train-templates (frozen matcher) + voicing-rise (DSP). Standardize,
sum, decide. Compare MFCC-only vs voicing-only vs fusion vs oracle. READ-ONLY. Prints + writes exp17_summary.txt.
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research" / "functionals"))
from infrastructure.acoustic import MfccDtwMatcher  # noqa: E402
from _loader import load_templates  # noqa: E402

m = MfccDtwMatcher(use_cmn=False)
OUT = []


def line(s):
    OUT.append(s); print(s)


class U:
    def __init__(self, f):
        self.pcm = (np.clip(f, -1, 1) * 32767).astype(np.int16).tobytes()


def trim(x):
    thr = 0.05 * np.abs(x).max(); idx = np.where(np.abs(x) > thr)[0]
    return x[idx[0]:idx[-1] + 1] if len(idx) > 10 else x


def periodicity(fr):
    f = fr - fr.mean(); e = float(np.dot(f, f))
    if e <= 1e-9:
        return 0.0
    return max((float(np.dot(f[:-l], f[l:])) / e for l in range(46, min(200, len(f)))), default=0.0)


def rv(seg):
    ps = [periodicity(seg[i:i + 400]) for i in range(0, max(1, len(seg) - 400), 160)]
    return float(np.mean(ps)) if ps else 0.0


def main():
    stg = load_templates(str(ROOT / "baby_state_stage_jkh.db"))
    Jt = [t["feat"] for t in stg if t["token"] == "j"]
    Kt = [t["feat"] for t in stg if t["token"] == "k"]
    clips = []
    for L in ("j", "k"):
        for p in sorted((ROOT / "eval" / "jk_raw" / L).glob("*.npy")):
            au = np.load(p).astype("float32")
            feat = m.extract_features(U(au))
            fb = feat.tobytes() if isinstance(feat, np.ndarray) else feat
            dJ = min(m.distance(fb, t) for t in Jt)
            dK = min(m.distance(fb, t) for t in Kt)
            x = trim(au); n = len(x)
            vrise = rv(x[int(0.33 * n):int(0.66 * n)]) - rv(x[:max(400, int(0.25 * n))])
            clips.append({"L": L, "style": p.stem.split("_")[-1], "dJ": dJ, "dK": dK, "vrise": vrise})

    lab = np.array([c["L"] for c in clips])
    s_mfcc = np.array([c["dK"] - c["dJ"] for c in clips])   # >0 -> J closer
    s_voice = np.array([-c["vrise"] for c in clips])         # >0 (low rise) -> J-like

    def z(a):
        return (a - a.mean()) / (a.std() + 1e-9)

    def acc(score):
        pred = np.where(score > 0, "j", "k")
        return 100 * np.mean(pred == lab)

    mfcc = acc(s_mfcc)
    voice = acc(s_voice)
    fusion = acc(z(s_mfcc) + z(s_voice))
    pm = np.where(s_mfcc > 0, "j", "k"); pv = np.where(s_voice > 0, "j", "k")
    oracle = 100 * np.mean((pm == lab) | (pv == lab))
    line("EXP-17  J/K FUSION (n=14, benchmark queries vs train templates)")
    line("  MFCC-only   = %.0f%%" % mfcc)
    line("  voicing-only= %.0f%%" % voice)
    line("  FUSION(z+z) = %.0f%%" % fusion)
    line("  oracle (either right) = %.0f%%  (headroom if perfectly fused)" % oracle)
    # which clips fusion fixes vs mfcc
    pf = np.where(z(s_mfcc) + z(s_voice) > 0, "j", "k")
    fixed = [clips[i]["L"].upper() + ":" + clips[i]["style"] for i in range(len(clips)) if pm[i] != lab[i] and pf[i] == lab[i]]
    broke = [clips[i]["L"].upper() + ":" + clips[i]["style"] for i in range(len(clips)) if pm[i] == lab[i] and pf[i] != lab[i]]
    line("  fusion vs MFCC: fixed %s ; broke %s" % (fixed or "-", broke or "-"))
    (ROOT / "research" / "functionals" / "exp17_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
