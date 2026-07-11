#!/usr/bin/env python
r"""EXP-12 GENERATOR-LAW extension: find the CLASS-DISCRIMINATIVE physical axis per wall pair.
Design law (EXP-11): a useful feature must push F_between RIGHT asymmetrically. Test which spectral component
carries identity by weighting the DTW frame-metric toward a physical axis:
  tilt   = C1-C2 (dims 0-1, spectral tilt/centroid)
  fine   = C7-C12 (dims 6-11, fine structure / place of articulation / frication)
  static = C1-C12 (dims 0-11)
  delta  = dC1-dC12 (dims 12-23, transitions/dynamics)
Report 2-way LOO acc + AUC per weighting; the winner = the physical discriminative axis. Check it pushes
F_between right (asymmetric). Isolated weighted-DTW (frozen matcher untouched). Usage: exp12 <db> <t1> <t2>
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "functionals"))
from _loader import load_templates  # noqa: E402

OUT = ROOT / "research" / "functionals" / "exp12_summary.txt"


def wdtw(X, Y, w):
    diff = X[:, None, :] - Y[None, :, :]
    C = np.einsum("ijk,k->ij", diff * diff, w)
    T1, T2 = C.shape
    D = np.full((T1 + 1, T2 + 1), np.inf); D[0, 0] = 0.0
    for i in range(1, T1 + 1):
        Ci = C[i - 1]
        Di, Dp = D[i], D[i - 1]
        for j in range(1, T2 + 1):
            Di[j] = Ci[j - 1] + min(Dp[j], Di[j - 1], Dp[j - 1])
    return D[T1, T2] / (T1 + T2)


def weights(name):
    w = np.ones(24)
    if name == "tilt":
        w[[0, 1]] = 3
    elif name == "fine":
        w[[6, 7, 8, 9, 10, 11]] = 3
    elif name == "static":
        w[0:12] = 3
    elif name == "delta":
        w[12:24] = 3
    return w


def main():
    db, t1, t2 = sys.argv[1], sys.argv[2], sys.argv[3]
    temps = [x for x in load_templates(str(ROOT / db)) if x["token"] in (t1, t2)]
    trajs = [x["traj"] for x in temps]
    lab = [x["token"] for x in temps]
    n = len(temps)
    lines = ["", "EXP-12  %s vs %s  (n=%d) — discriminative-axis search" % (t1.upper(), t2.upper(), n)]
    lines.append("  weighting   2way-acc   AUC(W<B)   min-within  min-between  margin")
    results = {}
    for wn in ["uniform", "tilt", "fine", "static", "delta"]:
        w = weights(wn)
        M = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                M[i, j] = M[j, i] = wdtw(trajs[i], trajs[j], w)
        # 2-way LOO
        correct = 0
        minw, minb = [], []
        for i in range(n):
            same = [M[i, j] for j in range(n) if j != i and lab[j] == lab[i]]
            diff = [M[i, j] for j in range(n) if lab[j] != lab[i]]
            if min(diff) >= min(same):
                correct += 1
            minw.append(min(same)); minb.append(min(diff))
        W = np.array([M[i, j] for i in range(n) for j in range(i + 1, n) if lab[i] == lab[j]])
        B = np.array([M[i, j] for i in range(n) for j in range(i + 1, n) if lab[i] != lab[j]])
        auc = float(np.mean(W[:, None] < B[None, :]))
        results[wn] = (correct / n, auc, np.mean(minw), np.mean(minb), np.mean(minb) - np.mean(minw))
        lines.append("  %-9s   %5.1f%%    %.3f      %7.2f     %7.2f    %6.2f"
                     % (wn, 100 * results[wn][0], auc, results[wn][2], results[wn][3], results[wn][4]))
    base = results["uniform"]
    best = max((k for k in results if k != "uniform"), key=lambda k: results[k][0])
    bg = results[best]
    lines.append("\n  baseline(uniform) acc=%.1f%%  best axis=%s acc=%.1f%% (%+.1f pts)"
                 % (100 * base[0], best.upper(), 100 * bg[0], 100 * (bg[0] - base[0])))
    dW = bg[2] - base[2]; dB = bg[3] - base[3]
    lines.append("  F-shift under %s: min-within %+.2f, min-between %+.2f -> %s"
                 % (best, dW, dB,
                    "CLASS-DISCRIMINATIVE (pushes rivals right more) = design law satisfied" if dB > dW
                    else "not asymmetric (nuisance-like)"))
    print("\n".join(lines))
    with open(OUT, "a") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
