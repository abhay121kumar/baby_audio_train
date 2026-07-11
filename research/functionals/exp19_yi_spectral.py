#!/usr/bin/env python
r"""EXP-19 test the Y/I onset-spectral coordinate (EXP-18 lead) CROSS-SESSION.
Feature = onset ZCR + onset centroid (+ centroid-rise), a session-invariant scalar set (analog of voicing for J/K).
Does it beat whole-clip DTW (86%) cross-session on v2_raw Y/I? z-params fit on TRAIN only (leakage-free).
Pure DSP, no training. READ-ONLY. Prints + writes exp19_summary.txt.
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from infrastructure.acoustic import MfccDtwMatcher  # noqa: E402

m = MfccDtwMatcher(use_cmn=False)
SR = 16000
W = np.ones(24)
OUT = []


def line(s):
    OUT.append(s); print(s)


def trim(x):
    thr = 0.05 * np.abs(x).max(); idx = np.where(np.abs(x) > thr)[0]
    return x[idx[0]:idx[-1] + 1] if len(idx) > 10 else x


def centroid(seg):
    if len(seg) < 32:
        return 0.0
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    fr = np.fft.rfftfreq(len(seg), 1.0 / SR)
    return float(np.sum(fr * X) / (np.sum(X) + 1e-9))


def zcr(seg):
    return float(np.mean(np.abs(np.diff(np.sign(seg)))) / 2) if len(seg) > 1 else 0.0


class U:
    def __init__(self, f):
        self.pcm = (np.clip(f, -1, 1) * 32767).astype(np.int16).tobytes()


def mfcc(path):
    f = m.extract_features(U(np.load(path).astype("float32")))
    if isinstance(f, (bytes, bytearray)):
        return np.frombuffer(f, np.float32).reshape(-1, 24)
    a = np.asarray(f, dtype=np.float32)
    return a.reshape(-1, 24) if a.ndim == 1 else a


def spec_feats(path):
    x = trim(np.load(path).astype("float32")); n = len(x)
    on = x[:max(400, int(0.25 * n))]; nuc = x[int(0.33 * n):int(0.66 * n)]
    return np.array([zcr(on), centroid(on), centroid(nuc) - centroid(on)])


def dtw(X, Y):
    d = X[:, None, :] - Y[None, :, :]
    C = np.einsum("ijk,k->ij", d * d, W); T1, T2 = C.shape
    D = np.full((T1 + 1, T2 + 1), np.inf); D[0, 0] = 0.0
    for i in range(1, T1 + 1):
        Ci, Di, Dp = C[i - 1], D[i], D[i - 1]
        for j in range(1, T2 + 1):
            Di[j] = Ci[j - 1] + min(Dp[j], Di[j - 1], Dp[j - 1])
    return D[T1, T2] / (T1 + T2)


def main():
    raw = ROOT / "eval" / "v2_raw"
    items = []
    for L in ("y", "i"):
        for p in sorted((raw / L).glob("*.npy")):
            sess = p.stem.split("_")[1].split("-")[0]
            items.append({"L": L, "sess": sess, "path": p})
    from collections import Counter
    top2 = [s for s, _ in Counter(it["sess"] for it in items).most_common(2)]
    A = [it for it in items if it["sess"] == top2[0]]
    B = [it for it in items if it["sess"] == top2[1]]
    line("EXP-19  Y/I onset-spectral CROSS-SESSION  train=%s(%d) test=%s(%d)" % (top2[0], len(A), top2[1], len(B)))

    # whole-clip DTW baseline
    Am = [(mfcc(a["path"]), a["L"]) for a in A]
    c = 0
    for b in B:
        qm = mfcc(b["path"])
        c += min(Am, key=lambda t: dtw(qm, t[0]))[1] == b["L"]
    line("  whole-clip DTW (baseline)      = %.0f%% (%d/%d)" % (100 * c / len(B), c, len(B)))

    # spectral features
    Af = [(spec_feats(a["path"]), a["L"]) for a in A]
    Bf = [(spec_feats(b["path"]), b["L"]) for b in B]
    mu = np.mean([f for f, _ in Af], 0); sd = np.std([f for f, _ in Af], 0) + 1e-9

    def z(f):
        return (f - mu) / sd

    for name, cols in [("zcr_on", [0]), ("centroid_on", [1]), ("cen_rise", [2]),
                       ("zcr+cen_on", [0, 1]), ("zcr+cen_on+rise", [0, 1, 2])]:
        cc = 0
        for f, L in Bf:
            nn = min(Af, key=lambda t: np.sum((z(f)[cols] - z(t[0])[cols]) ** 2))
            cc += nn[1] == L
        line("  onset-spectral [%-16s] = %.0f%% (%d/%d)" % (name, 100 * cc / len(B), cc, len(B)))
    (ROOT / "research" / "functionals" / "exp19_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
