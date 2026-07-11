#!/usr/bin/env python
r"""EXP-04 (segment/regime). Is the wall-pair identity localized in a REGIME (onset/nucleus/coda)?
2-way LOO 1-NN with DTW restricted to each regime vs whole-clip. Regimes are PROPORTIONAL (rate-normalized).
Pre-registered: onset should win for J/K and Y/I; coda for S/F. Kill = whole-clip >= every regime.
READ-ONLY frozen matcher + DBs. Appends research/functionals/exp04_summary.txt (E:).
Usage: exp04_regime.py <db> <tok1> <tok2>
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research" / "functionals"))
from infrastructure.acoustic import MfccDtwMatcher  # noqa: E402  (frozen, READ-ONLY)
from _loader import load_templates  # noqa: E402

m = MfccDtwMatcher(use_cmn=False)
OUT = ROOT / "research" / "functionals" / "exp04_summary.txt"

REGIMES = {
    "whole": (0.0, 1.0),
    "onset20": (0.0, 0.20),
    "onset33": (0.0, 0.33),
    "nucleus": (0.33, 0.66),
    "coda": (0.66, 1.0),
}


def seg(traj, lo, hi):
    T = traj.shape[0]
    a, b = int(lo * T), max(int(hi * T), int(lo * T) + 2)
    b = min(b, T)
    s = traj[a:b]
    return np.ascontiguousarray(s.astype("float32")).tobytes()


def main():
    db, t1, t2 = sys.argv[1], sys.argv[2], sys.argv[3]
    temps = load_templates(str(ROOT / db))
    clips = [(t["token"], t["traj"]) for t in temps if t["token"] in (t1, t2)]
    n1 = sum(1 for c in clips if c[0] == t1); n2 = len(clips) - n1
    lines = ["", "EXP-04 regime test  %s vs %s  (db=%s, n=%d: %s=%d %s=%d)"
             % (t1.upper(), t2.upper(), db, len(clips), t1.upper(), n1, t2.upper(), n2)]
    for name, (lo, hi) in REGIMES.items():
        segs = [seg(tr, lo, hi) for _, tr in clips]
        correct = 0
        for i in range(len(clips)):
            best, bd = None, float("inf")
            for j in range(len(clips)):
                if i == j:
                    continue
                d = m.distance(segs[i], segs[j])
                if d < bd:
                    bd, best = d, clips[j][0]
            correct += (best == clips[i][0])
        acc = 100.0 * correct / len(clips)
        lines.append("  %-8s 2-way LOO acc = %5.1f%% (%d/%d)" % (name, acc, correct, len(clips)))
    print("\n".join(lines))
    with open(OUT, "a") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
