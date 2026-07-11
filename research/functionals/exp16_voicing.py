#!/usr/bin/env python
r"""EXP-16 VOICING test (the un-refuted physical lever for J/K). Compute periodicity (voicing) from RAW audio:
 v_onset  = mean autocorr-peak periodicity of the onset (first 25%)   [J voiced /dʒ/ high, K voiceless /k/ low]
 v_rise   = nucleus voicing - onset voicing  [K voiceless->voiced = big rise; J voiced->voiced = small] (session-inv)
 zcr_onset= onset zero-crossing rate  [voiceless/burst high]
Test: do these separate J/K where MFCC-DTW (8/14) failed? Do they FIX the 6 MFCC errors? Pure DSP, no training.
READ-ONLY raw. Prints + writes exp16_summary.txt (E:).
"""
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
SR = 16000
OUT = []
# MFCC-DTW heard (from benchmark debug-20260706-212143)
MFCC = {("j", "normal"): "j", ("j", "low"): "j", ("j", "high"): "k", ("j", "quiet"): "j",
        ("j", "loud"): "k", ("j", "fast"): "j", ("j", "slow"): "k",
        ("k", "normal"): "j", ("k", "low"): "k", ("k", "high"): "k", ("k", "quiet"): "j",
        ("k", "loud"): "k", ("k", "fast"): "k", ("k", "slow"): "j"}


def line(s):
    OUT.append(s); print(s)


def trim(x):
    thr = 0.05 * np.abs(x).max()
    idx = np.where(np.abs(x) > thr)[0]
    return x[idx[0]:idx[-1] + 1] if len(idx) > 10 else x


def periodicity(frame):
    f = frame - frame.mean()
    e = float(np.dot(f, f))
    if e <= 1e-9:
        return 0.0
    best = 0.0
    for lag in range(46, min(200, len(f))):
        r = float(np.dot(f[:-lag], f[lag:])) / e
        if r > best:
            best = r
    return best


def region_voicing(seg):
    fl, hop = 400, 160
    ps = [periodicity(seg[i:i + fl]) for i in range(0, max(1, len(seg) - fl), hop)]
    return float(np.mean(ps)) if ps else 0.0


def main():
    clips = []
    for L in ("j", "k"):
        for p in sorted((ROOT / "eval" / "jk_raw" / L).glob("*.npy")):
            style = p.stem.split("_")[-1]
            x = trim(np.load(p).astype("float32"))
            n = len(x)
            v_on = region_voicing(x[:max(400, int(0.25 * n))])
            v_nuc = region_voicing(x[int(0.33 * n):int(0.66 * n)])
            on = x[:max(400, int(0.25 * n))]
            zcr = float(np.mean(np.abs(np.diff(np.sign(on)))) / 2)
            clips.append({"L": L, "style": style, "v_on": v_on, "v_rise": v_nuc - v_on, "zcr": zcr})

    def stat(key):
        j = [c[key] for c in clips if c["L"] == "j"]; k = [c[key] for c in clips if c["L"] == "k"]
        auc = np.mean([1.0 if a > b else 0.0 for a in j for b in k])  # P(J>K)
        return np.mean(j), np.mean(k), auc

    line("EXP-16  VOICING from raw J/K (n=14). MFCC-DTW baseline = 8/14 (57%)")
    for key, desc, want in [("v_on", "onset voicing", "J>K"), ("v_rise", "voicing rise nuc-onset", "K>J"),
                            ("zcr", "onset ZCR", "K>J")]:
        mj, mk, auc = stat(key)
        line("  %-22s J=%.3f  K=%.3f  AUC(J>K)=%.2f   (expect %s)" % (desc, mj, mk, auc, want))

    # 2-way LOO using best single voicing feature: pick the one with |AUC-0.5| max
    feats = ["v_on", "v_rise", "zcr"]
    aucs = {f: stat(f)[2] for f in feats}
    best = max(feats, key=lambda f: abs(aucs[f] - 0.5))
    sign = 1 if aucs[best] > 0.5 else -1  # J has larger (sign=1) or smaller
    # LOO nearest-threshold on best feature
    correct = 0
    for i, c in enumerate(clips):
        others = [o for k, o in enumerate(clips) if k != i]
        # predict by nearest other clip's feature
        nn = min(others, key=lambda o: abs(o[best] - c[best]))
        correct += nn["L"] == c["L"]
    line("\n  best voicing feature = %s (AUC %.2f). voicing-only 1-NN LOO 2-way = %d/14 (%.0f%%)"
         % (best, aucs[best], correct, 100 * correct / 14))

    # does voicing FIX the MFCC errors?
    line("\n  do voicing cues fix the 6 MFCC errors? (error = MFCC heard != truth)")
    fixable = 0
    mj_on, mk_on, _ = stat("v_on")
    thr = 0.5 * (mj_on + mk_on)
    for c in clips:
        heard = MFCC[(c["L"], c["style"])]
        if heard == c["L"]:
            continue
        v_pred = "j" if c["v_on"] > thr else "k"
        ok = v_pred == c["L"]
        fixable += ok
        line("    %s:%-7s MFCC->%s WRONG | v_on=%.2f -> voicing says %s  %s"
             % (c["L"].upper(), c["style"], heard.upper(), c["v_on"], v_pred.upper(), "FIX" if ok else "miss"))
    line("  voicing would FIX %d of the 6 MFCC errors (onset-voicing threshold %.2f)" % (fixable, thr))
    (ROOT / "research" / "functionals" / "exp16_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
