#!/usr/bin/env python
r"""PHASE II / P2-01: energy-cumulative PHASE-ANCHORED windows (rate-invariant by construction) vs proportional.
Boundaries via cumulative energy P[n]: onset=[0,15%], nucleus=[15%,80%], coda=[80%,100%].
Primary (Phase-II, cross-session): does energy-anchored onset RESCUE the Y/I onset observable that proportional
cropping could not (EXP-14: proportional onset 71% < whole 86% cross-session)? v2_raw Day1->Day2.
Secondary (within-session): does energy-anchored coda improve the S/F frication centroid (vs proportional 0.90)?
Pure DSP, READ-ONLY. Prints + writes p2_01_summary.txt.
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


def energy_phases(x, frame=160):
    """Return (onset, nucleus, coda) by cumulative-energy boundaries 15% / 80% (rate-invariant)."""
    x = trim(x)
    E = np.array([np.sum(x[i:i + frame] ** 2) for i in range(0, max(1, len(x) - frame), frame)])
    if E.sum() <= 0 or len(E) < 3:
        n = len(x); return x[:n // 3], x[n // 3:2 * n // 3], x[2 * n // 3:]
    P = np.cumsum(E) / E.sum()
    s1 = int(np.searchsorted(P, 0.15) * frame)
    s2 = int(np.searchsorted(P, 0.80) * frame)
    s1 = max(s1, 80); s2 = max(s2, s1 + 80)
    return x[:s1], x[s1:s2], x[s2:]


def prop_phases(x):
    x = trim(x); n = len(x)
    return x[:max(80, n // 4)], x[n // 3:2 * n // 3], x[2 * n // 3:]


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


def mfcc(x):
    f = m.extract_features(U(x))
    if isinstance(f, (bytes, bytearray)):
        return np.frombuffer(f, np.float32).reshape(-1, 24)
    a = np.asarray(f, dtype=np.float32)
    return a.reshape(-1, 24) if a.ndim == 1 else a


def dtw(A, B):
    d = A[:, None, :] - B[None, :, :]; C = np.einsum("ijk,k->ij", d * d, W); T1, T2 = C.shape
    D = np.full((T1 + 1, T2 + 1), np.inf); D[0, 0] = 0.0
    for i in range(1, T1 + 1):
        Ci, Di, Dp = C[i - 1], D[i], D[i - 1]
        for j in range(1, T2 + 1):
            Di[j] = Ci[j - 1] + min(Dp[j], Di[j - 1], Dp[j - 1])
    return D[T1, T2] / (T1 + T2)


def auc(a, b):
    return float(np.mean([1.0 if x > y else 0.0 for x in a for y in b])) if a and b else 0.5


def main():
    # ---- Primary: cross-session Y/I ----
    raw = ROOT / "eval" / "v2_raw"
    items = []
    for L in ("y", "i"):
        for p in sorted((raw / L).glob("*.npy")):
            sess = p.stem.split("_")[1].split("-")[0]
            items.append({"L": L, "sess": sess, "x": np.load(p).astype("float32")})
    from collections import Counter
    top2 = [s for s, _ in Counter(it["sess"] for it in items).most_common(2)]
    A = [it for it in items if it["sess"] == top2[0]]; B = [it for it in items if it["sess"] == top2[1]]
    line("PHASE II / P2-01  energy-anchored windows.  Y/I CROSS-SESSION train=%s(%d) test=%s(%d)"
         % (top2[0], len(A), top2[1], len(B)))

    def onset_feat(x, kind):
        on = (energy_phases(x)[0] if kind == "energy" else prop_phases(x)[0])
        return np.array([zcr(on), centroid(on)])

    # baseline whole-clip DTW
    Am = [(mfcc(a["x"]), a["L"]) for a in A]
    c = sum(min(Am, key=lambda t: dtw(mfcc(b["x"]), t[0]))[1] == b["L"] for b in B)
    line("  whole-clip DTW                 = %.0f%% (%d/%d)" % (100 * c / len(B), c, len(B)))
    for kind in ("prop", "energy"):
        Af = [(onset_feat(a["x"], kind), a["L"]) for a in A]
        mu = np.mean([f for f, _ in Af], 0); sd = np.std([f for f, _ in Af], 0) + 1e-9
        cc = 0
        for b in B:
            fb = (onset_feat(b["x"], kind) - mu) / sd
            nn = min(Af, key=lambda t: np.sum((fb - (t[0] - mu) / sd) ** 2))
            cc += nn[1] == b["L"]
        line("  onset-spectral [%s-anchored] = %.0f%% (%d/%d)" % (kind, 100 * cc / len(B), cc, len(B)))

    # ---- Secondary: S/F coda centroid, energy vs proportional (within-session) ----
    line("\n  S/F coda frication centroid (within-session): energy-anchored vs proportional")
    sf = {L: [np.load(p).astype("float32") for p in sorted((ROOT / "eval" / "sf_raw" / L).glob("*.npy"))]
          for L in ("s", "f")}
    for kind in ("prop", "energy"):
        cod = {L: [centroid((energy_phases(x)[2] if kind == "energy" else prop_phases(x)[2])) for x in sf[L]]
               for L in ("s", "f")}
        line("  coda-centroid [%s]: S=%.0f F=%.0f  AUC(S>F)=%.2f"
             % (kind, np.mean(cod["s"]), np.mean(cod["f"]), auc(cod["s"], cod["f"])))
    (ROOT / "research" / "functionals" / "p2_01_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
