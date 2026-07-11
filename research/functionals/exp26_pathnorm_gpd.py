#!/usr/bin/env python
r"""EXP-26 path-length-K normalized DTW for the GPD tail test. My DTW normalizes by (n+m) (max path), NOT the
actual optimal path length K. Hypothesis (advisor): true d_norm = cost/K makes the GPD shape xi rate-invariant
(xi_fast ~= xi_slow), proving rate is a PURE affine gauge and the EXP-21 shape deformation was an extensive-DTW
artifact. Recompute golden within-fast/slow with K-tracked DTW; GPD-MoM xi under both (n+m) and K norm. READ-ONLY.
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = []


def line(s):
    OUT.append(s); print(s)


def dtw_K(X, Y):
    """Return (raw accumulated cost, K = optimal path length, n+m)."""
    diff = X[:, None, :] - Y[None, :, :]
    C = (diff * diff).sum(2)
    T1, T2 = C.shape
    D = np.full((T1 + 1, T2 + 1), np.inf); D[0, 0] = 0.0
    for i in range(1, T1 + 1):
        Ci, Di, Dp = C[i - 1], D[i], D[i - 1]
        for j in range(1, T2 + 1):
            Di[j] = Ci[j - 1] + min(Dp[j], Di[j - 1], Dp[j - 1])
    # backtrace to count K
    i, j, K = T1, T2, 0
    while i > 0 and j > 0:
        K += 1
        cands = ((D[i - 1, j - 1], i - 1, j - 1), (D[i - 1, j], i - 1, j), (D[i, j - 1], i, j - 1))
        _, i, j = min(cands, key=lambda t: t[0])
    return float(D[T1, T2]), K, T1 + T2


def gpd_mom(d):
    d = np.sort(d); u = np.percentile(d, 15)
    y = u - d[d < u]; y = y[y > 0]
    if len(y) < 8:
        return None
    m = y.mean(); v = y.var()
    if v <= 1e-12:
        return None
    return 0.5 * (1 - m ** 2 / v)


def main():
    cdir = ROOT / "eval" / "golden_v1" / "clips"
    clips = []
    for p in sorted(cdir.glob("*.npy")):
        parts = p.stem.split("_")
        if len(parts) >= 3:
            clips.append((parts[1], parts[2], np.load(p).astype("float32")))
    Dnm = {"fast": [], "slow": []}
    Dk = {"fast": [], "slow": []}
    n = len(clips)
    for i in range(n):
        for j in range(n):
            if i != j and clips[i][0] == clips[j][0] and clips[i][1] in ("fast", "slow"):
                cost, K, nm = dtw_K(clips[i][2], clips[j][2])
                Dnm[clips[i][1]].append(cost / nm)
                Dk[clips[i][1]].append(cost / K)
    line("EXP-26  path-K normalized DTW GPD  (golden within-fast/slow)")
    xnm_f = gpd_mom(np.array(Dnm["fast"])); xnm_s = gpd_mom(np.array(Dnm["slow"]))
    xk_f = gpd_mom(np.array(Dk["fast"])); xk_s = gpd_mom(np.array(Dk["slow"]))
    line("  normalization by (n+m) [current]: xi_fast=%.3f xi_slow=%.3f  |diff|=%.3f" %
         (xnm_f, xnm_s, abs(xnm_f - xnm_s)))
    line("  normalization by actual K [test] : xi_fast=%.3f xi_slow=%.3f  |diff|=%.3f" %
         (xk_f, xk_s, abs(xk_f - xk_s)))
    # mean path length fast vs slow (does slow really take more steps?)
    line("  (K reflects path length; if slow paths are longer, K-norm should shrink the xi gap)")
    verdict = ("PURE GAUGE supported: K-norm shrinks |xi_fast-xi_slow| from %.3f to %.3f"
               % (abs(xnm_f - xnm_s), abs(xk_f - xk_s))) if abs(xk_f - xk_s) < abs(xnm_f - xnm_s) * 0.6 else \
        ("NOT a pure gauge / K-norm does not remove the shape deformation (|diff| %.3f -> %.3f)"
         % (abs(xnm_f - xnm_s), abs(xk_f - xk_s)))
    line("  VERDICT: " + verdict)
    (ROOT / "research" / "functionals" / "exp26_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
