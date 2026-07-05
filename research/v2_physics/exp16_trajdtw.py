#!/usr/bin/env python
r"""V2-physics EXP-16 — DTW ON FORMANT TRAJECTORIES (isolated; CHARTER.md). 2026-07-05.

Advisor's #1: every prior rep collapses the utterance to ONE vector before matching. Test the SEQUENCE
model instead — keep X(t)=(F1,F2,F3)_t and elastically match trajectories with DTW. This is a different
SIGNAL MODEL, not another descriptor; it was the untested axis behind my (premature) 'phase complete'.
Compare cross-session (train Jul-4, test Jul-5):
  FORMANT-TRAJ-DTW : DTW on z-scored (F1,F2,F3) per-frame sequences   [NEW]
  FORMANT-5-EW     : the static champion (Euclidean 1-NN)             [69.4% baseline]
  MFCC-DTW         : the PRODUCTION V1 approach (24-dim frames + DTW)  [reference]
Report accuracy AND mean margin (d_2nd-class / d_1st-class; >1 = confident). Reads ONLY eval/v2_raw +
frozen READ-ONLY. FAST FOREGROUND (subsample frames for speed; E: only)."""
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
from bench import LETTERS, _autocorr as ac, _levinson, rep_formant  # noqa: E402

matcher = MfccDtwMatcher(use_cmn=False)
NFFT, HOP = 400, 160


def formant_seq(seg):
    """Per-frame [F1,F2,F3] over VOICED frames (energy-gated); NaN-interpolated; subsampled to <=18 frames."""
    sig = np.asarray(seg, np.float64)
    if sig.size < NFFT:
        sig = np.pad(sig, (0, NFFT - sig.size))
    F, E = [], []
    for i in range(1 + (len(sig) - NFFT) // HOP):
        fr = sig[i * HOP:i * HOP + NFFT]; E.append(np.sqrt(np.mean(fr ** 2)))
        w = fr * np.hamming(NFFT); w = np.append(w[0], w[1:] - 0.97 * w[:-1])
        r = ac(w, 16)
        if r[0] == 0:
            F.append([np.nan] * 3); continue
        fb = sorted(f for f, bw in
                    ((np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi),
                      -0.5 * (SR / np.pi) * np.log(np.abs(z) + 1e-12))
                     for z in np.roots(_levinson(r, 16)) if np.imag(z) > 0.01)
                    if 90 < f < 4000 and bw < 600)
        F.append([fb[0] if len(fb) > 0 else np.nan, fb[1] if len(fb) > 1 else np.nan,
                  fb[2] if len(fb) > 2 else np.nan])
    F = np.array(F); E = np.array(E)
    thr = 0.2 * (E.max() + 1e-9); F = F[E >= thr] if (E >= thr).any() else F
    for d in range(3):                                       # interpolate NaNs per dim
        col = F[:, d]; m = ~np.isnan(col)
        if m.sum() >= 2:
            F[:, d] = np.interp(np.arange(len(col)), np.where(m)[0], col[m])
        else:
            F[:, d] = np.nan_to_num(col, nan=[500, 1500, 2500][d])
    if len(F) > 18:
        F = F[np.linspace(0, len(F) - 1, 18).astype(int)]     # subsample for DTW speed
    return F


def mfcc_seq(seg):
    ms = int(len(seg) / SR * 1000)
    pcm = (np.asarray(seg, "float32") * 32768.0).astype("int16").tobytes()
    m = np.frombuffer(matcher.extract_features(UtteranceDTO(uuid.uuid4().hex, pcm, SR, 0, ms, ms)),
                      "float32").reshape(-1, _FEAT_DIM)
    if len(m) > 18:
        m = m[np.linspace(0, len(m) - 1, 18).astype(int)]
    return m


def dtw(A, B):
    C = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    n, m = C.shape
    D = np.full((n + 1, m + 1), np.inf); D[0, 0] = 0.0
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


def load(tag, fn):
    d = []
    for L in LETTERS:
        for p in sorted((ROOT / "eval" / "v2_raw" / L).glob(f"{L}_{tag}_*.npy")):
            seg, pk, du, wy = _analyze(np.load(p))
            if seg is not None:
                d.append((L, fn(np.asarray(seg, np.float64))))
    return d


def zscore_seqs(train, test):
    allf = np.vstack([s for _, s in train])
    mu, sd = allf.mean(0), allf.std(0) + 1e-9
    return ([(L, (s - mu) / sd) for L, s in train], [(L, (s - mu) / sd) for L, s in test])


def eval_dtw(train, test):
    ok, margins = 0, []
    for yl, q in test:
        dists = {}
        for L, r in train:
            dd = dtw(q, r)
            if dd < dists.get(L, np.inf):
                dists[L] = dd
        ranked = sorted(dists.items(), key=lambda kv: kv[1])
        ok += (ranked[0][0] == yl)
        if len(ranked) > 1 and ranked[0][1] > 0:
            margins.append(ranked[1][1] / ranked[0][1])
    return ok / len(test), float(np.mean(margins))


def eval_static(train, test):
    Xtr = np.vstack([v for _, v in train]); ytr = [L for L, _ in train]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; A = (Xtr - mu) / sd
    ok, margins = 0, []
    for yl, v in test:
        q = (v - mu) / sd
        dcls = {}
        for L, x in zip(ytr, A):
            dd = np.sqrt(((q - x) ** 2).sum())
            if dd < dcls.get(L, np.inf):
                dcls[L] = dd
        ranked = sorted(dcls.items(), key=lambda kv: kv[1])
        ok += (ranked[0][0] == yl)
        if len(ranked) > 1 and ranked[0][1] > 0:
            margins.append(ranked[1][1] / ranked[0][1])
    return ok / len(test), float(np.mean(margins))


def main():
    out = open(ROOT / "logs" / "research-exp16-20260705.log", "w", encoding="utf-8", buffering=1)
    def log(*a): print(*a); print(*a, file=out)
    s = sessions_full()
    log(f"EXP-16 TRAJECTORY-DTW  train={s[-2]} test={s[-1]}  chance 14.3%\n")
    log(f"  {'method':22} {'x-session':>10} {'mean-margin':>12}")
    # FORMANT-TRAJ-DTW
    ftr, fte = zscore_seqs(load(s[-2], formant_seq), load(s[-1], formant_seq))
    a, mgn = eval_dtw(ftr, fte); log(f"  {'FORMANT-TRAJ-DTW':22} {a*100:>9.1f}% {mgn:>12.3f}")
    # MFCC-DTW (production V1)
    mtr, mte = zscore_seqs(load(s[-2], mfcc_seq), load(s[-1], mfcc_seq))
    a, mgn = eval_dtw(mtr, mte); log(f"  {'MFCC-DTW (V1 prod)':22} {a*100:>9.1f}% {mgn:>12.3f}")
    # FORMANT-5-EW static champion
    str_, ste = load(s[-2], rep_formant), load(s[-1], rep_formant)
    a, mgn = eval_static(str_, ste); log(f"  {'FORMANT-5 static':22} {a*100:>9.1f}% {mgn:>12.3f}")
    log("\n  Q: does keeping the TEMPORAL sequence (DTW) beat collapsing to a static vector?")
    log("  higher margin = more confident/stable identity (advisor item 7). n=1 speaker, 2 sessions. DONE")
    out.close()


if __name__ == "__main__":
    main()
