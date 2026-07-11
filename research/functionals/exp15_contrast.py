#!/usr/bin/env python
r"""EXP-15 fix the onset failure: a SESSION-INVARIANT within-utterance contrast (onset_mean - nucleus_mean).
Session shifts cancel in the difference; the glide contrast (Y big, I small) survives. Test cross-session Y/I
vs whole-clip (86%) and onset-crop (71%, refuted). Isolated; frozen extract READ-ONLY. Prints + writes txt.
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from infrastructure.acoustic import MfccDtwMatcher  # noqa: E402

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


def crop(t, a, b):
    T = t.shape[0]
    return t[max(0, int(a * T)):max(int(a * T) + 1, int(b * T))]


class U:
    def __init__(self, f):
        self.pcm = (np.clip(f, -1, 1) * 32767).astype(np.int16).tobytes()


def feats(path):
    f = m.extract_features(U(np.load(path).astype("float32")))
    if isinstance(f, (bytes, bytearray)):
        return np.frombuffer(f, np.float32).reshape(-1, 24)
    a = np.asarray(f, dtype=np.float32)
    return a.reshape(-1, 24) if a.ndim == 1 else a


def contrast(t):
    return crop(t, 0.0, 0.33).mean(0) - crop(t, 0.33, 0.66).mean(0)


def main():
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
    line("EXP-15  Y/I CROSS-SESSION  train=%s(%d) test=%s(%d)" % (top2[0], len(A), top2[1], len(B)))

    def acc_dtw(frac):
        c = 0
        for q in B:
            best = min(A, key=lambda a: dtw(crop(q["traj"], 0, frac), crop(a["traj"], 0, frac)))
            c += best["L"] == q["L"]
        return 100 * c / len(B)

    def acc_contrast():
        cA = [(contrast(a["traj"]), a["L"]) for a in A]
        c = 0
        for q in B:
            cq = contrast(q["traj"])
            best = min(cA, key=lambda x: np.sum((cq - x[0]) ** 2))
            c += best[1] == q["L"]
        return 100 * c / len(B)

    line("  whole-clip DTW            = %.0f%%" % acc_dtw(1.0))
    line("  onset(1/3) crop DTW       = %.0f%%   (refuted last run)" % acc_dtw(0.33))
    line("  onset-nucleus CONTRAST    = %.0f%%   (session-invariant, NEW)" % acc_contrast())
    # magnitude check: is Y's contrast bigger than I's? (the physical claim)
    ymag = np.mean([np.linalg.norm(contrast(it["traj"])) for it in items if it["L"] == "y"])
    imag = np.mean([np.linalg.norm(contrast(it["traj"])) for it in items if it["L"] == "i"])
    line("  contrast magnitude: Y=%.2f  I=%.2f  (physical claim: Y glide > I) -> %s"
         % (ymag, imag, "holds" if ymag > imag else "does NOT hold"))
    (ROOT / "research" / "functionals" / "exp15_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
