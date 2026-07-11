#!/usr/bin/env python
r"""EXP-21 (Q1 rigorous): GPD tail test of the rate-invariance. Fixes EXP-09's partly-trivial KS-collapse by
looking ONLY at the LEFT TAIL (min-distance region that governs NN classification). Per Fisher-Tippett-Gnedenko,
the tail -> Generalized Pareto (GPD). Fit shape xi + scale sigma (METHOD OF MOMENTS, stable at small n) to the
lowest 15% of within-fast / within-slow / within-normal / between distances.
Non-trivial if: xi_within,fast ~= xi_within,slow (rate = pure gauge) AND xi_within != xi_between (tail carries id);
and sigma should scale with the measured affine alpha (EXP-09 ~1.32). READ-ONLY golden features. Prints + writes.
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from infrastructure.acoustic import MfccDtwMatcher  # noqa: E402

m = MfccDtwMatcher(use_cmn=False)
OUT = []


def line(s):
    OUT.append(s); print(s)


def gpd_mom(d):
    """Method-of-moments GPD fit to LEFT-tail exceedances of distances d (lowest 15%)."""
    d = np.sort(d)
    u = np.percentile(d, 15)
    y = u - d[d < u]            # exceedances below threshold, y>0
    y = y[y > 0]
    if len(y) < 8:
        return None, None, len(y)
    mmean = y.mean(); v = y.var()
    if v <= 1e-12:
        return None, None, len(y)
    xi = 0.5 * (1 - mmean ** 2 / v)     # Hosking-Wallis MoM
    sigma = 0.5 * mmean * (mmean ** 2 / v + 1)
    return float(xi), float(sigma), len(y)


def main():
    cdir = ROOT / "eval" / "golden_v1" / "clips"
    clips = []
    for p in sorted(cdir.glob("*.npy")):
        parts = p.stem.split("_")
        if len(parts) < 3:
            continue
        clips.append((parts[1], parts[2], np.ascontiguousarray(np.load(p).astype("float32")).tobytes()))
    D = {"fast": [], "normal": [], "slow": []}
    between = []
    # within-letter all-pairs (bucket by each endpoint's rate); between = sampled cross-letter
    n = len(clips)
    rng_step = max(1, (n * n) // 800)   # subsample between pairs to stay fast
    cnt = 0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if clips[i][0] == clips[j][0]:      # same letter -> within
                d = m.distance(clips[i][2], clips[j][2])
                if clips[i][1] in D:
                    D[clips[i][1]].append(d)
            else:
                cnt += 1
                if cnt % rng_step == 0:          # sampled between
                    between.append(m.distance(clips[i][2], clips[j][2]))
    line("EXP-21  GPD left-tail test (MoM). n_within: fast=%d normal=%d slow=%d  between=%d"
         % (len(D["fast"]), len(D["normal"]), len(D["slow"]), len(between)))
    res = {}
    for name, arr in [("within-fast", D["fast"]), ("within-normal", D["normal"]),
                      ("within-slow", D["slow"]), ("between", between)]:
        xi, sig, ny = gpd_mom(np.array(arr))
        res[name] = (xi, sig)
        line("  %-14s  xi=%s  sigma=%s  (tail n=%d)"
             % (name, "%.3f" % xi if xi is not None else "n/a",
                "%.2f" % sig if sig is not None else "n/a", ny))
    # verdicts
    line("")
    xf, xs = res["within-fast"][0], res["within-slow"][0]
    xw = np.nanmean([v[0] for k, v in res.items() if k.startswith("within") and v[0] is not None])
    xb = res["between"][0]
    if None not in (xf, xs):
        line("  rate-invariance of tail SHAPE: |xi_fast - xi_slow| = %.3f  (small => rate is a pure gauge)"
             % abs(xf - xs))
    sf, ss = res["within-fast"][1], res["within-slow"][1]
    if None not in (sf, ss) and sf:
        line("  scale ratio sigma_slow/sigma_fast = %.2f  (EXP-09 affine alpha ~1.32 => expect ~1.3 if gauge)"
             % (ss / sf))
    if xb is not None:
        line("  tail carries IDENTITY? |xi_within - xi_between| = %.3f  (large => tail shape differs by class)"
             % abs(xw - xb))
    line("  NON-TRIVIAL iff: xi_fast~=xi_slow AND xi_within != xi_between. Else tail is generic (trivial).")
    (ROOT / "research" / "functionals" / "exp21_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
