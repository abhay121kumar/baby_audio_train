#!/usr/bin/env python
r"""EXP-14 harden the Y/I onset improvement (no new data):
 A) v2_raw Y/I CROSS-SESSION (train older session, test newer): does onset-crop beat whole-clip leakage-free?
 B) vowels A/E, U/O: does onset-crop HURT sustained vowels? (=> the lever must be class-conditional, not global)
Isolated weighted-DTW; frozen extract_features READ-ONLY. Prints + writes exp14_summary.txt (E:).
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
W = np.ones(24)
OUT = []


def line(s):
    OUT.append(s); print(s)


def dtw(X, Y):
    diff = X[:, None, :] - Y[None, :, :]
    C = np.einsum("ijk,k->ij", diff * diff, W)
    T1, T2 = C.shape
    D = np.full((T1 + 1, T2 + 1), np.inf); D[0, 0] = 0.0
    for i in range(1, T1 + 1):
        Ci, Di, Dp = C[i - 1], D[i], D[i - 1]
        for j in range(1, T2 + 1):
            Di[j] = Ci[j - 1] + min(Dp[j], Di[j - 1], Dp[j - 1])
    return D[T1, T2] / (T1 + T2)


def crop(t, frac):
    return t if frac >= 1 else t[:max(2, int(frac * t.shape[0]))]


class U:
    def __init__(self, f):
        self.pcm = (np.clip(f, -1, 1) * 32767).astype(np.int16).tobytes()


def feats(path):
    f = m.extract_features(U(np.load(path).astype("float32")))
    if isinstance(f, (bytes, bytearray)):
        return np.frombuffer(f, np.float32).reshape(-1, 24)
    a = np.asarray(f, dtype=np.float32)
    return a.reshape(-1, 24) if a.ndim == 1 else a


def partA():
    raw = ROOT / "eval" / "v2_raw"
    items = []
    for L in ("y", "i"):
        for p in sorted((raw / L).glob("*.npy")):
            sess = p.stem.split("_")[1].split("-")[0]
            items.append({"L": L, "sess": sess, "traj": feats(p)})
    from collections import Counter
    top2 = [s for s, _ in Counter(it["sess"] for it in items).most_common(2)]
    A = [it for it in items if it["sess"] == top2[0]]
    B = [it for it in items if it["sess"] == top2[1]]
    line("A) v2_raw Y/I CROSS-SESSION  train=%s(%d) test=%s(%d)" % (top2[0], len(A), top2[1], len(B)))
    for frac, nm in [(1.0, "whole"), (0.33, "onset(1/3)")]:
        c = 0
        for q in B:
            best = min(A, key=lambda a: dtw(crop(q["traj"], frac), crop(a["traj"], frac)))
            c += best["L"] == q["L"]
        line("   %-11s cross-session 2-way acc = %.0f%% (%d/%d)" % (nm, 100 * c / len(B), c, len(B)))


def partB():
    line("\nB) vowels: does onset-crop HURT sustained vowels? (2-way LOO)")
    for t1, t2 in [("a", "e"), ("u", "o")]:
        temps = [x for x in load_templates(str(ROOT / "baby_state_stage_jkh.db")) if x["token"] in (t1, t2)]
        lab = [x["token"] for x in temps]; n = len(temps)
        for frac, nm in [(1.0, "whole"), (0.33, "onset(1/3)")]:
            trs = [crop(x["traj"], frac) for x in temps]
            M = np.zeros((n, n))
            for i in range(n):
                for j in range(i + 1, n):
                    M[i, j] = M[j, i] = dtw(trs[i], trs[j])
            c = sum(1 for i in range(n)
                    if min(M[i, j] for j in range(n) if lab[j] != lab[i])
                    >= min(M[i, j] for j in range(n) if j != i and lab[j] == lab[i]))
            line("   %s/%s %-11s 2-way LOO = %.0f%%" % (t1.upper(), t2.upper(), nm, 100 * c / n))


def main():
    line("EXP-14  harden the Y/I onset lever")
    partA()
    partB()
    (ROOT / "research" / "functionals" / "exp14_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
