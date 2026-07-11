#!/usr/bin/env python
r"""EXP-11 matrix stage: compute rows [lo,hi) of the golden 105x105 DTW distance matrix, save to E:.
Chunked so each foreground call stays fast. READ-ONLY frozen matcher.
Usage: exp11_matrix.py <lo> <hi>
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from infrastructure.acoustic import MfccDtwMatcher  # noqa: E402

m = MfccDtwMatcher(use_cmn=False)
OUTDIR = ROOT / "research" / "functionals"


def load():
    clips = []
    for p in sorted((ROOT / "eval" / "golden_v1" / "clips").glob("*.npy")):
        parts = p.stem.split("_")
        if len(parts) < 3:
            continue
        clips.append((parts[1], parts[2],
                      np.ascontiguousarray(np.load(p).astype("float32")).tobytes()))
    return clips


def main():
    lo, hi = int(sys.argv[1]), int(sys.argv[2])
    clips = load()
    n = len(clips)
    if lo == 0:
        with open(OUTDIR / "exp11_labels.tsv", "w") as f:
            f.write("\n".join("%s\t%s" % (c[0], c[1]) for c in clips))
    rows = np.zeros((hi - lo, n), dtype="float32")
    for ii, i in enumerate(range(lo, hi)):
        for j in range(n):
            rows[ii, j] = 0.0 if i == j else m.distance(clips[i][2], clips[j][2])
    np.save(OUTDIR / ("exp11_rows_%d_%d.npy" % (lo, hi)), rows)
    print("saved rows [%d,%d) of %d" % (lo, hi, n))


if __name__ == "__main__":
    main()
