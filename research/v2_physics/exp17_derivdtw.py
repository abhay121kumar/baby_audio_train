#!/usr/bin/env python
r"""V2-physics EXP-17 — DERIVATIVE-DTW on smoothed formant trajectories (isolated; CHARTER.md). 2026-07-05.

Advisor's ⭐: exp16 mixed CAPACITY (24 vs 3 dims) with SIGNAL MODEL. Isolate the model: keep the 3-formant
rep, and test whether adding MOTION inside the alignment helps. NOT exp06 (which differentiated noisy
summary stats): here we SMOOTH the trajectory (cubic fit), take analytic derivative, and put velocity in
the DTW LOCAL COST:  c = |F_i-F_j|^2 + beta*|Fdot_i - Fdot_j|^2 ; sweep beta.
Also: bandwidth-weighted local cost (advisor #2). Margin = d2-d1 (advisor #4, not the unstable ratio).
Baselines: beta=0 (plain formant-traj-DTW 69.4%), MFCC-DTW (75.5%, the capacity champion).
Reads ONLY eval/v2_raw + frozen READ-ONLY. FAST FOREGROUND (subsample<=18 frames; E: only)."""
from __future__ import annotations

import pathlib
import sys
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research" / "v2_physics"))

import numpy as np  # noqa: E402

from enroll_letters import SR, _analyze  # noqa: E402
from core.dto import UtteranceDTO  # noqa: E402
from infrastructure.acoustic import MfccDtwMatcher, _FEAT_DIM  # noqa: E402
from bench import LETTERS, _autocorr as ac, _levinson  # noqa: E402

matcher = MfccDtwMatcher(use_cmn=False)
NFFT, HOP, MAXLEN = 400, 160, 18


def formant_traj(seg):
    """Smoothed [F1,F2,F3] + [F1dot,F2dot,F3dot] per (subsampled) frame; also mean bandwidth per formant."""
    sig = np.asarray(seg, np.float64)
    if sig.size < NFFT:
        sig = np.pad(sig, (0, NFFT - sig.size))
    F, B, E = [], [], []
    for i in range(1 + (len(sig) - NFFT) // HOP):
        fr = sig[i * HOP:i * HOP + NFFT]; E.append(np.sqrt(np.mean(fr ** 2)))
        w = fr * np.hamming(NFFT); w = np.append(w[0], w[1:] - 0.97 * w[:-1])
        r = ac(w, 16)
        if r[0] == 0:
            F.append([np.nan] * 3); B.append([np.nan] * 3); continue
        fb = sorted((np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi),
                     -0.5 * (SR / np.pi) * np.log(np.abs(z) + 1e-12))
                    for z in np.roots(_levinson(r, 16)) if np.imag(z) > 0.01)
        fb = [(f, bw) for f, bw in fb if 90 < f < 4000 and bw < 600]
        F.append([fb[k][0] if len(fb) > k else np.nan for k in range(3)])
        B.append([fb[k][1] if len(fb) > k else np.nan for k in range(3)])
    F = np.array(F); B = np.array(B); E = np.array(E)
    thr = 0.2 * (E.max() + 1e-9); keep = E >= thr
    if keep.any():
        F, B = F[keep], B[keep]
    n = len(F)
    t = np.linspace(0, 1, n)
    ts = np.linspace(0, 1, min(MAXLEN, n))
    Fs, Fd = [], []
    for d in range(3):
        col = F[:, d]; m = ~np.isnan(col)
        y = np.interp(t, t[m], col[m]) if m.sum() >= 2 else np.full(n, [500, 1500, 2500][d])
        deg = min(3, max(1, n - 1))
        p = np.polyfit(t, y, deg)                        # SMOOTH model (advisor: differentiate the smooth curve)
        Fs.append(np.polyval(p, ts)); Fd.append(np.polyval(np.polyder(p, 1), ts))
    meanB = [float(np.nanmean(B[:, d])) if np.any(~np.isnan(B[:, d])) else 300.0 for d in range(3)]
    return np.stack(Fs, 1), np.stack(Fd, 1), np.array(meanB)   # (T,3),(T,3),(3,)


def mfcc_traj(seg):
    ms = int(len(seg) / SR * 1000)
    pcm = (np.asarray(seg, "float32") * 32768.0).astype("int16").tobytes()
    m = np.frombuffer(matcher.extract_features(UtteranceDTO(uuid.uuid4().hex, pcm, SR, 0, ms, ms)),
                      "float32").reshape(-1, _FEAT_DIM)
    return m[np.linspace(0, len(m) - 1, min(MAXLEN, len(m))).astype(int)] if len(m) > MAXLEN else m


def dtw(A, B):
    C = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    n, m = C.shape; D = np.full((n + 1, m + 1), np.inf); D[0, 0] = 0.0
    for i in range(1, n + 1):
        Di, Dp, Ci = D[i], D[i - 1], C[i - 1]
        for j in range(1, m + 1):
            Di[j] = Ci[j - 1] + min(Dp[j], Di[j - 1], Dp[j - 1])
    return D[n, m] / (n + m)


def sessions_full():
    per = {}
    for L in LETTERS:
        for p in (ROOT / "eval" / "v2_raw" / L).glob(f"{L}_*.npy"):
            per.setdefault(p.stem.split("_")[1], set()).add(L)
    return sorted(t for t, ls in per.items() if set(LETTERS) <= ls)


def load(tag):
    d = []
    for L in LETTERS:
        for p in sorted((ROOT / "eval" / "v2_raw" / L).glob(f"{L}_{tag}_*.npy")):
            seg, pk, du, wy = _analyze(np.load(p))
            if seg is not None:
                s = np.asarray(seg, np.float64)
                d.append((L, formant_traj(s), mfcc_traj(s)))
    return d


def eval_cross(train, test, build):
    """build(entry)->sequence matrix; 1-NN by DTW; returns acc + mean margin (d2-d1 in sd units)."""
    tr = [(L, build(e)) for L, e, m in train]
    te = [(L, build(e)) for L, e, m in test]
    ok, margins = 0, []
    for yl, q in te:
        dcls = {}
        for L, r in tr:
            dd = dtw(q, r)
            if dd < dcls.get(L, np.inf):
                dcls[L] = dd
        ranked = sorted(dcls.values())
        best = min(dcls, key=dcls.get)
        ok += (best == yl)
        if len(ranked) > 1:
            margins.append(ranked[1] - ranked[0])
    mg = np.array(margins); return ok / len(te), float(mg.mean() / (mg.std() + 1e-9))


def main():
    out = open(ROOT / "logs" / "research-exp17-20260705.log", "w", encoding="utf-8", buffering=1)
    def log(*a): print(*a); print(*a, file=out)
    s = sessions_full(); train, test = load(s[-2]), load(s[-1])
    # per-dim z-score stats from train (advisor #5), on F and Fdot separately
    allF = np.vstack([e[0] for _, e, m in train]); muF, sdF = allF.mean(0), allF.std(0) + 1e-9
    allD = np.vstack([e[1] for _, e, m in train]); muD, sdD = allD.mean(0), allD.std(0) + 1e-9
    log(f"EXP-17 DERIVATIVE-DTW  train={s[-2]} test={s[-1]}  chance 14.3%\n")

    def builder(beta):
        def b(e):
            Fz = (e[0] - muF) / sdF
            if beta == 0:
                return Fz
            Dz = (e[1] - muD) / sdD
            return np.concatenate([Fz, np.sqrt(beta) * Dz], axis=1)
        return b

    log("  DERIVATIVE-DTW: local cost = |F|^2 + beta*|Fdot|^2 (Fdot from SMOOTHED trajectory):")
    log(f"  {'beta':>6} {'x-session':>10} {'margin(d2-d1/sd)':>16}")
    for beta in (0.0, 0.25, 0.5, 1.0, 2.0):
        a, mg = eval_cross(train, test, builder(beta))
        tag = "  (= plain formant-traj-DTW)" if beta == 0 else ""
        log(f"  {beta:>6.2f} {a*100:>9.1f}% {mg:>16.3f}{tag}")

    # bandwidth-weighted position cost (advisor #2): weight each formant dim by 1/mean-B
    def bw_builder(e):
        w = 1.0 / (e[2] + 1e-6); w = w / w.sum() * 3        # normalize weights ~O(1)
        return ((e[0] - muF) / sdF) * np.sqrt(w)
    a, mg = eval_cross(train, test, bw_builder)
    log(f"\n  bandwidth-weighted position-DTW = {a*100:.1f}%  margin {mg:.3f}")

    # capacity champion reference
    def mfcc_b(_e):
        return None
    tr = [(L, m) for L, e, m in train]; te = [(L, m) for L, e, m in test]
    ok = 0
    for yl, q in te:
        dcls = {}
        for L, r in tr:
            dd = dtw(q, r)
            if dd < dcls.get(L, np.inf):
                dcls[L] = dd
        ok += (min(dcls, key=dcls.get) == yl)
    log(f"  MFCC-DTW (capacity champion, 24d) = {ok/len(te)*100:.1f}%")
    log("\n  Q: does motion-in-alignment lift formant-DTW toward the capacity champion, or plateau below?")
    log("  isolates SIGNAL MODEL (3-formant rep fixed). n=1 speaker, 2 sessions. DONE")
    out.close()


if __name__ == "__main__":
    main()
