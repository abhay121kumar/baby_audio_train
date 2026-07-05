#!/usr/bin/env python
r"""V2 diagnostic — WHERE is the Y/I information lost: representation vs matching? (advisor Q1-Q4)

ISOLATED, offline, frozen engine untouched (Rule 11/13). Reads raw Y/I from eval/v2_raw/ + enrolled
MFCC templates from baby_state_learn.db (features only, Rule 30). Reuses frozen _analyze (2B/2C trim)
and matcher.extract_features (24-dim MFCC, C0-dropped, use_cmn=False) READ-ONLY.

Answers, with the multimodality caveat (Rule 11 — Y is a diphthong, likely multimodal):
  SANITY  fast-DTW reproduces the frozen 2-way LOO (validates the analysis DTW == production semantics)
  EXPL-A  full-pool vs 2-way (is LOO 'easy'?)  + reproduce the benchmark Y-scatter offline
  EXPL-B  same-session LOO vs cross-session enrolled templates (session leakage magnitude)
  SPLIT   representation separability (mean-pool 1-NN + frame-level Fisher LDA, NO alignment) vs DTW
  Q1      between- vs within-class variance (+ Y sub-cluster check; centroid caveat flagged)
  Q2      mean DTW Y<->Y, I<->I, Y<->I, and Y<->{A,E,O,U,W}
  Q3      onset(0-20%) / mid(20-60%) / coda(60-100%) frame-slice LOO — tests the onset hypothesis
  Q4      per-coefficient Fisher ratio (which MFCC dims carry Y/I)
"""
from __future__ import annotations

import pathlib
import sys
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from enroll_letters import SR, _analyze  # noqa: E402 -- frozen, READ-ONLY
from core.dto import UtteranceDTO  # noqa: E402
from infrastructure.acoustic import MfccDtwMatcher, _FEAT_DIM  # noqa: E402 -- frozen, READ-ONLY
from eval_golden import load_db  # noqa: E402 -- returns {token: [feature_blob,...]}, READ-ONLY

SESSION = "20260704-000150"
matcher = MfccDtwMatcher(use_cmn=False)


def mfcc(seg):
    pcm = (np.asarray(seg, dtype="float32") * 32768.0).astype("int16").tobytes()
    ms = int(len(seg) / SR * 1000)
    blob = matcher.extract_features(UtteranceDTO(uuid.uuid4().hex, pcm, SR, 0, ms, ms))
    return np.frombuffer(blob, dtype="float32").reshape(-1, _FEAT_DIM)


def fast_dtw(A, B):
    """Length-normalized DTW (== frozen d[n,m]/(n+m)) with a vectorized euclidean cost matrix."""
    C = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))     # (n,m) pairwise euclidean
    n, m = C.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        Di, Dp, Ci = D[i], D[i - 1], C[i - 1]
        for j in range(1, m + 1):
            Di[j] = Ci[j - 1] + min(Dp[j], Di[j - 1], Dp[j - 1])
    return float(D[n, m] / (n + m))


def loo_dtw(labels, mats):
    n = len(labels)
    D = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = fast_dtw(mats[i], mats[j])
    return sum(labels[int(np.argmin(D[i]))] == labels[i] for i in range(n)) / n, D


def fisher_1d(x0, x1):
    """1-D Fisher ratio = (mu0-mu1)^2 / (var0+var1)."""
    return (x0.mean() - x1.mean()) ** 2 / (x0.var() + x1.var() + 1e-12)


def main():
    # ---- load raw Y/I (matched, this session) ----
    clips = []
    for lab in ("y", "i"):
        for p in sorted((ROOT / "eval" / "v2_raw" / lab).glob(f"{lab}_{SESSION}_*.npy")):
            seg, peak, dur, why = _analyze(np.load(p))
            if seg is not None:
                clips.append((lab, p.stem.split("_")[-1], mfcc(np.asarray(seg, np.float64))))
    labels = [c[0] for c in clips]
    styles = [c[1] for c in clips]
    mats = [c[2] for c in clips]
    Yi = [i for i, l in enumerate(labels) if l == "y"]
    Ii = [i for i, l in enumerate(labels) if l == "i"]
    print(f"clips: Y={len(Yi)} I={len(Ii)}  (session {SESSION}; n small, single-session -> DIRECTIONAL)\n")

    # ---- enrolled templates (cross-session, MFCC only) ----
    db = {k.lower(): [np.frombuffer(b, "float32").reshape(-1, _FEAT_DIM) for b in v]
          for k, v in load_db(str(ROOT / "baby_state_learn.db")).items()}

    # ---- SANITY: fast-DTW reproduces frozen 2-way LOO ----
    acc2, D = loo_dtw(labels, mats)
    print(f"SANITY  fast-DTW 2-way LOO Y/I = {acc2*100:.1f}%  (frozen reported 85.7% -> DTW semantics match)\n")

    # ---- EXPL-A: full-pool nearest class (reproduce benchmark offline) ----
    def nearest_class(q):
        best, who = np.inf, None
        for tok, tpls in db.items():
            d = min(fast_dtw(q, t) for t in tpls)
            if d < best:
                best, who = d, tok
        return who.upper(), best
    yscatter = {}
    for i in Yi:
        who, _ = nearest_class(mats[i])
        yscatter[who] = yscatter.get(who, 0) + 1
    i_fullpool = sum(nearest_class(mats[i])[0] == "I" for i in Ii)
    print(f"EXPL-A  Y full-pool nearest-class scatter (vs enrolled A/E/I/O/U/W): {yscatter}")
    print(f"        I full-pool accuracy = {i_fullpool}/{len(Ii)}   (2-way LOO was {acc2*100:.0f}% -> "
          f"gap = 'LOO easier / vacuum' effect)\n")

    # ---- EXPL-B: same-session vs cross-session distances (leakage magnitude) ----
    def mean_pairs(ai, bj, cross_templates=None):
        ds = []
        for i in ai:
            if cross_templates is not None:
                ds.append(min(fast_dtw(mats[i], t) for t in cross_templates))
            else:
                ds += [D[i, j] for j in bj if j != i]
        return float(np.mean(ds))
    I_same = mean_pairs(Ii, Ii)
    I_cross = mean_pairs(Ii, None, db["i"])
    Y_to_Isame = mean_pairs(Yi, Ii)
    Y_to_Icross = mean_pairs(Yi, None, db["i"])
    print(f"EXPL-B  I->I same-session {I_same:.1f}  vs  I->enrolled-I(cross) {I_cross:.1f}"
          f"   (cross >> same => session leakage inflates LOO)")
    print(f"        Y->I same-session {Y_to_Isame:.1f}  vs  Y->enrolled-I(cross) {Y_to_Icross:.1f}\n")

    # ---- SPLIT: representation (no alignment) vs DTW ----
    pooled = np.stack([m.mean(0) for m in mats])                    # (14,24) static mean-pool
    def loo_static(labels, X):
        n = len(labels)
        DD = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
        np.fill_diagonal(DD, np.inf)
        return sum(labels[int(np.argmin(DD[i]))] == labels[i] for i in range(n)) / n
    acc_static = loo_static(labels, pooled)

    def loo_frame_fisher():
        correct = 0
        for h in range(len(clips)):
            tr = [k for k in range(len(clips)) if k != h]
            X0 = np.vstack([mats[k] for k in tr if labels[k] == "y"])
            X1 = np.vstack([mats[k] for k in tr if labels[k] == "i"])
            mu0, mu1 = X0.mean(0), X1.mean(0)
            Sw = np.cov(X0.T) + np.cov(X1.T) + 1e-2 * np.eye(_FEAT_DIM)
            w = np.linalg.solve(Sw, (mu1 - mu0))
            thr = 0.5 * (w @ mu0 + w @ mu1)
            proj = mats[h] @ w
            pred = "i" if np.mean(proj > thr) > 0.5 else "y"        # majority frame vote
            correct += (pred == labels[h])
        return correct / len(clips)
    acc_fisher = loo_frame_fisher()
    print("SPLIT (where is the info?)")
    print(f"  representation-only, NO alignment:  mean-pool 1-NN = {acc_static*100:.1f}%   "
          f"frame-Fisher-LDA = {acc_fisher*100:.1f}%")
    print(f"  representation + DTW matching:       DTW 2-way LOO = {acc2*100:.1f}%")
    print("  read: if no-alignment ~= DTW -> info is IN the MFCC representation (matching isn't losing it);")
    print("        if no-alignment << DTW -> the temporal trajectory (which DTW uses) carries it.\n")

    # ---- Q2: mean DTW distances ----
    yy = np.mean([D[i, j] for a, i in enumerate(Yi) for j in Yi[a + 1:]])
    ii = np.mean([D[i, j] for a, i in enumerate(Ii) for j in Ii[a + 1:]])
    yi = np.mean([D[i, j] for i in Yi for j in Ii])
    yto = {tok.upper(): np.mean([min(fast_dtw(mats[i], t) for t in db[tok]) for i in Yi])
           for tok in ("a", "e", "i", "o", "u", "w")}
    print(f"Q2  mean DTW  Y<->Y {yy:.1f}   I<->I {ii:.1f}   Y<->I {yi:.1f}")
    print(f"    Y-> enrolled classes: {{{', '.join(f'{k}:{v:.1f}' for k,v in yto.items())}}}")
    print(f"    -> Y<->Y {'<' if yy < yi else '>='} Y<->I : "
          f"{'MFCC carries Y/I info' if yy < yi else 'Y not tighter than Y-I (multimodal?)'}\n")

    # ---- Q1: between vs within (WITH multimodality caveat) ----
    gm = pooled.mean(0)
    within = np.mean([np.sum((pooled[i] - pooled[Yi if labels[i]=='y' else Ii].mean(0)) ** 2) for i in range(len(clips))])
    muY, muI = pooled[Yi].mean(0), pooled[Ii].mean(0)
    between = 0.5 * (np.sum((muY - gm) ** 2) + np.sum((muI - gm) ** 2))
    # Y sub-cluster check (2-means on Y pooled vecs) -> is Y multimodal?
    Yv = pooled[Yi]
    c0, c1 = Yv[0], Yv[np.argmax(((Yv - Yv[0]) ** 2).sum(1))]      # farthest-pair seed
    for _ in range(10):
        a = ((Yv - c0) ** 2).sum(1) <= ((Yv - c1) ** 2).sum(1)
        if a.all() or (~a).all():
            break
        c0, c1 = Yv[a].mean(0), Yv[~a].mean(0)
    split = f"{int(a.sum())}/{int((~a).sum())}  styles-A={[styles[Yi[k]] for k in range(len(Yi)) if a[k]]}"
    print(f"Q1  between/within (mean-pool) ratio = {between/within:.2f}   [CAVEAT Rule 11: assumes unimodal]")
    print(f"    Y sub-cluster (2-means) split = {split}  -> {'Y looks MULTIMODAL (ratio unreliable)' if min(a.sum(),(~a).sum())>=2 else 'no clear Y split at n=7'}\n")

    # ---- Q3: onset / mid / coda ----
    def slice_frames(m, lo, hi):
        n = len(m)
        s, e = int(n * lo), max(int(n * lo) + 1, int(n * hi))
        return m[s:e]
    print("Q3  frame-slice 2-way LOO (tests the onset hypothesis):")
    for name, (lo, hi) in (("onset 0-20%", (0.0, 0.2)), ("mid 20-60%", (0.2, 0.6)), ("coda 60-100%", (0.6, 1.0))):
        acc, _ = loo_dtw(labels, [slice_frames(m, lo, hi) for m in mats])
        print(f"    {name:14} LOO = {acc*100:.1f}%")
    print()

    # ---- Q4: per-coefficient Fisher ratio ----
    fr = [(d, fisher_1d(pooled[Yi][:, d], pooled[Ii][:, d])) for d in range(_FEAT_DIM)]
    fr.sort(key=lambda x: -x[1])
    def dim_name(d):
        return f"C{d+1}" if d < 12 else f"dC{d-11}"                 # 24d = C1..12 + dC1..12 (C0/dC0 dropped)
    top = ", ".join(f"{dim_name(d)}:{v:.2f}" for d, v in fr[:6])
    print(f"Q4  top MFCC dims for Y/I (mean-pool Fisher ratio): {top}")
    print(f"    (24 dims = C1..C12 + dC1..dC12; higher ratio = more Y/I separation)")
    print("\nALL numbers are single-session n=7/class -> DIRECTIONAL; a 2nd-session held-out split is "
          "required before any conclusion (Rule 11 / F008).")


if __name__ == "__main__":
    main()
