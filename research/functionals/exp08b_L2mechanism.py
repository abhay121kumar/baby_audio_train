#!/usr/bin/env python
r"""EXP-08b L2 MECHANISM: does the representation lever (onset-weighting for Y/I) work by DEFORMING F --
specifically pushing F_between's LEFT TAIL to the RIGHT (rivals farther) rather than just 'raising accuracy'?
Compare whole-clip vs onset(first 1/3) DTW on Y/I: within/between CDFs, AUC, and the per-query decision margin
decomposed into (min_between up?) vs (min_within down?). If onset raises min_between more than min_within,
representation changes are confirmed to act THROUGH F, unifying with coverage. READ-ONLY. Prints + writes txt.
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


def seg(traj, frac):
    if frac >= 1.0:
        s = traj
    else:
        T = traj.shape[0]
        s = traj[:max(int(frac * T), 2)]
    return np.ascontiguousarray(s.astype("float32")).tobytes()


def cdf_stats(temps, lab, frac):
    feats = [seg(t["traj"], frac) for t in temps]
    n = len(temps)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = m.distance(feats[i], feats[j])
    W = np.array([M[i, j] for i in range(n) for j in range(i + 1, n) if lab[i] == lab[j]])
    B = np.array([M[i, j] for i in range(n) for j in range(i + 1, n) if lab[i] != lab[j]])
    auc = float(np.mean(W[:, None] < B[None, :]))
    minw, minb, margins = [], [], []
    for i in range(n):
        sw = min(M[i, j] for j in range(n) if j != i and lab[j] == lab[i])
        sb = min(M[i, j] for j in range(n) if lab[j] != lab[i])
        minw.append(sw); minb.append(sb); margins.append(sb - sw)
    return {"Wp10": np.percentile(W, 10), "Bp10": np.percentile(B, 10),
            "auc": auc, "min_within": np.mean(minw), "min_between": np.mean(minb),
            "margin": np.mean(margins), "acc": float(np.mean(np.array(margins) > 0))}


def main():
    temps = [x for x in load_templates(str(ROOT / "baby_state_stage_jkh.db")) if x["token"] in ("y", "i")]
    lab = [t["token"] for t in temps]
    line("EXP-08b  L2 mechanism: does onset-weighting push F_between's left tail RIGHT? (Y/I, n=%d)" % len(temps))
    whole = cdf_stats(temps, lab, 1.0)
    onset = cdf_stats(temps, lab, 0.33)
    line("\n                    whole-clip     onset(1/3)     delta")
    for k, name in [("Wp10", "F_within p10"), ("Bp10", "F_between p10"),
                    ("min_within", "mean min-within"), ("min_between", "mean min-between"),
                    ("margin", "mean margin(B-W)"), ("auc", "AUC P(W<B)"), ("acc", "2-way acc")]:
        line("  %-16s  %8.3f     %8.3f     %+8.3f" % (name, whole[k], onset[k], onset[k] - whole[k]))
    dW = onset["min_within"] - whole["min_within"]
    dB = onset["min_between"] - whole["min_between"]
    line("\n  MECHANISM: onset changes mean min-within by %+.2f and mean min-between by %+.2f." % (dW, dB))
    if dB > dW and (onset["margin"] > whole["margin"]):
        line("  => onset pushes RIVALS (F_between) away MORE than it moves own-class -> the representation change"
             " acts by DEFORMING F_between's left tail RIGHTWARD. L2 CONFIRMED: representation == an F-deformation,"
             " unified with coverage (which fills F_within's left tail).")
    else:
        line("  => onset does NOT primarily push F_between right; the improvement comes from another deformation."
             " L2 mechanism NOT the rightward-rival-push story; re-examine.")
    (ROOT / "research" / "functionals" / "exp08b_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
