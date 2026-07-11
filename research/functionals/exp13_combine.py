#!/usr/bin/env python
r"""EXP-13 build a NEW Y/I formula by STACKING what helped: TIME (onset crop, EXP-04) x SPECTRAL (fine dims,
EXP-12). Does onset x fine beat onset alone? 2-way LOO on Y/I. Isolated weighted-DTW; frozen matcher untouched.
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "functionals"))
from _loader import load_templates  # noqa: E402

OUT = ROOT / "research" / "functionals" / "exp13_summary.txt"


def wdtw(X, Y, w):
    diff = X[:, None, :] - Y[None, :, :]
    C = np.einsum("ijk,k->ij", diff * diff, w)
    T1, T2 = C.shape
    D = np.full((T1 + 1, T2 + 1), np.inf); D[0, 0] = 0.0
    for i in range(1, T1 + 1):
        Ci, Di, Dp = C[i - 1], D[i], D[i - 1]
        for j in range(1, T2 + 1):
            Di[j] = Ci[j - 1] + min(Dp[j], Di[j - 1], Dp[j - 1])
    return D[T1, T2] / (T1 + T2)


def crop(traj, frac):
    if frac >= 1.0:
        return traj
    return traj[:max(2, int(frac * traj.shape[0]))]


def fine_w():
    w = np.ones(24); w[[6, 7, 8, 9, 10, 11]] = 3; return w


def acc2(temps, lab, frac, w):
    trs = [crop(t["traj"], frac) for t in temps]
    n = len(temps)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = wdtw(trs[i], trs[j], w)
    c = 0
    for i in range(n):
        same = min(M[i, j] for j in range(n) if j != i and lab[j] == lab[i])
        diff = min(M[i, j] for j in range(n) if lab[j] != lab[i])
        c += diff >= same
    return 100.0 * c / n


def main():
    temps = [x for x in load_templates(str(ROOT / "baby_state_stage_jkh.db")) if x["token"] in ("y", "i")]
    lab = [x["token"] for x in temps]
    uni, fine = np.ones(24), fine_w()
    rows = [
        ("whole + uniform (baseline)", acc2(temps, lab, 1.0, uni)),
        ("whole + fine", acc2(temps, lab, 1.0, fine)),
        ("onset(1/3) + uniform", acc2(temps, lab, 0.33, uni)),
        ("onset(1/3) + fine  [STACKED]", acc2(temps, lab, 0.33, fine)),
        ("onset(1/2) + fine", acc2(temps, lab, 0.5, fine)),
    ]
    lines = ["", "EXP-13  Y/I new-formula stacking (2-way LOO, n=%d)" % len(temps)]
    for name, a in rows:
        lines.append("  %-30s %5.1f%%" % (name, a))
    best = max(rows[1:], key=lambda r: r[1])
    lines.append("  => best = %s at %.1f%% (baseline whole+uniform %.1f%%)" % (best[0], best[1], rows[0][1]))
    print("\n".join(lines))
    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
