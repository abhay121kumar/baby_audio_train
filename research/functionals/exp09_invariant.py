#!/usr/bin/env python
r"""EXP-09 INVARIANT test: does F(d|theta) COLLAPSE onto a universal shape under theta-dependent rescaling?
Q: is F_slow(d) ~= F_fast(alpha*d + beta)?  (data-collapse / scaling-symmetry, statistical-physics style)
If yes -> the invariant is the STANDARDIZED distribution SHAPE; rate is a location-scale SYMMETRY, not identity.
GUARD (non-triviality): within-rate collapse must beat the within-vs-between null, else it's just positivity.
READ-ONLY frozen matcher + golden vowels (rate-labeled). Prints + writes exp09_summary.txt (E:).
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


def ks(a, b):
    a = np.sort(a); b = np.sort(b)
    grid = np.concatenate([a, b])
    Fa = np.searchsorted(a, grid, side="right") / len(a)
    Fb = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(Fa - Fb)))


def standardize(d):
    med = np.median(d); iqr = np.percentile(d, 75) - np.percentile(d, 25)
    return (d - med) / (iqr + 1e-9)


def main():
    cdir = ROOT / "eval" / "golden_v1" / "clips"
    clips = []
    for p in sorted(cdir.glob("*.npy")):
        parts = p.stem.split("_")
        if len(parts) < 3:
            continue
        clips.append({"letter": parts[1], "style": parts[2],
                      "feat": np.ascontiguousarray(np.load(p).astype("float32")).tobytes()})
    letters = sorted({c["letter"] for c in clips})
    # within-class distances bucketed by QUERY rate; between-class pooled (null)
    D = {"fast": [], "normal": [], "slow": []}
    between = []
    for i, c in enumerate(clips):
        for j, o in enumerate(clips):
            if j == i:
                continue
            d = m.distance(c["feat"], o["feat"])
            if o["letter"] == c["letter"]:
                if c["style"] in D:
                    D[c["style"]].append(d)
            else:
                between.append(d)
    for k in D:
        D[k] = np.array(D[k])
    between = np.array(between)
    within_all = np.concatenate([D["fast"], D["normal"], D["slow"]])

    line("EXP-09  INVARIANT: does F(d|rate) collapse under location-scale rescaling?")
    line("  medians: fast=%.2f normal=%.2f slow=%.2f  between=%.2f" %
         (np.median(D["fast"]), np.median(D["normal"]), np.median(D["slow"]), np.median(between)))

    # affine fit fast->slow via QQ
    q = np.linspace(5, 95, 19)
    xf, xs = np.percentile(D["fast"], q), np.percentile(D["slow"], q)
    A = np.vstack([xf, np.ones_like(xf)]).T
    (alpha, beta), *_ = np.linalg.lstsq(A, xs, rcond=None)
    pred = alpha * xf + beta
    R2 = 1 - np.sum((xs - pred) ** 2) / np.sum((xs - xs.mean()) ** 2)
    raw_ks = ks(D["fast"], D["slow"])
    aff_ks = ks(alpha * D["fast"] + beta, D["slow"])
    line("\n  fast->slow affine fit: alpha=%.3f beta=%+.2f  R^2=%.3f  (alpha>1 = slow stretched; beta>0 = shifted right)"
         % (alpha, beta, R2))
    line("  KS(fast,slow) raw = %.3f   after affine = %.3f   -> affine removes %.0f%% of the gap"
         % (raw_ks, aff_ks, 100 * (1 - aff_ks / raw_ks) if raw_ks else 0))

    # scaling collapse across rates (standardized)
    zf, zn, zs = standardize(D["fast"]), standardize(D["normal"]), standardize(D["slow"])
    coll = max(ks(zf, zn), ks(zn, zs), ks(zf, zs))
    # null: within vs between standardized shape
    zw, zb = standardize(within_all), standardize(between)
    null = ks(zw, zb)
    line("\n  scaling collapse (standardized): max pairwise KS across rates = %.3f" % coll)
    line("  NULL (standardized within vs between shape) KS = %.3f" % null)
    verdict = ("INVARIANT SUPPORTED: rates collapse (%.3f) MUCH better than within-vs-between (%.3f) -> the "
               "standardized SHAPE is invariant; rate acts as a location-scale symmetry." % (coll, null)) \
        if coll < 0.6 * null else \
        ("WEAK/absent: rate collapse (%.3f) not clearly better than null (%.3f) -> no clean scaling invariant "
         "(may be trivial positivity)." % (coll, null))
    line("\n  VERDICT: " + verdict)
    (ROOT / "research" / "functionals" / "exp09_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
