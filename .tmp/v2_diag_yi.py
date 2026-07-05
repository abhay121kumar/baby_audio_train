#!/usr/bin/env python
r"""V2 diagnostics #2 — Y/I raw clips: advisor issues 3/4/5 (2026-07-04).

ISOLATED, offline, frozen untouched. n=7/class single-session -> DIRECTIONAL.
  SLICES   extended frame windows (0-20/0-40/0-60/20-60/40-100/60-100) — does the cue extend past 20%?
  CLUSTER  non-Gaussian metrics on the DTW distance matrix: silhouette + nearest-neighbor purity
           (replaces Fisher, which assumes unimodal Gaussians — but Y is multimodal)
  YMODES   Y 2-medoid sub-cluster + silhouette of the split (is the 4/3 split real structure?)
  MATRIX   the advisor's centerpiece: per Y clip (by style) distance to same-session Y/I and to every
           enrolled class -> is STYLE the hidden variable?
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
from eval_golden import load_db  # noqa: E402

SESSION = "20260704-000150"
matcher = MfccDtwMatcher(use_cmn=False)


def mfcc(seg):
    pcm = (np.asarray(seg, dtype="float32") * 32768.0).astype("int16").tobytes()
    ms = int(len(seg) / SR * 1000)
    blob = matcher.extract_features(UtteranceDTO(uuid.uuid4().hex, pcm, SR, 0, ms, ms))
    return np.frombuffer(blob, dtype="float32").reshape(-1, _FEAT_DIM)


def fast_dtw(A, B):
    C = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    n, m = C.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        Di, Dp, Ci = D[i], D[i - 1], C[i - 1]
        for j in range(1, m + 1):
            Di[j] = Ci[j - 1] + min(Dp[j], Di[j - 1], Dp[j - 1])
    return float(D[n, m] / (n + m))


def pair_D(mats):
    n = len(mats)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = fast_dtw(mats[i], mats[j])
    return D


def loo_acc(labels, D):
    n = len(labels)
    DD = D.copy()
    np.fill_diagonal(DD, np.inf)
    return sum(labels[int(np.argmin(DD[i]))] == labels[i] for i in range(n)) / n


def silhouette(labels, D):
    """Mean silhouette from a precomputed distance matrix (no Gaussian assumption)."""
    n = len(labels)
    ss = []
    for i in range(n):
        same = [j for j in range(n) if j != i and labels[j] == labels[i]]
        a = np.mean([D[i, j] for j in same]) if same else 0.0
        bs = []
        for lab in set(labels) - {labels[i]}:
            oth = [j for j in range(n) if labels[j] == lab]
            bs.append(np.mean([D[i, j] for j in oth]))
        b = min(bs) if bs else 0.0
        ss.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(ss))


def two_medoids(D, idx):
    """2-medoid split of the items in idx using distance matrix D; returns (assign, sil_of_split)."""
    sub = D[np.ix_(idx, idx)]
    n = len(idx)
    m0, m1 = np.unravel_index(np.argmax(sub), sub.shape)         # farthest-pair seed
    for _ in range(10):
        a = sub[:, m0] <= sub[:, m1]
        if a.all() or (~a).all():
            break
        c0 = [i for i in range(n) if a[i]]
        c1 = [i for i in range(n) if not a[i]]
        m0 = c0[int(np.argmin([sub[np.ix_(c0, [i])].sum() for i in c0]))]
        m1 = c1[int(np.argmin([sub[np.ix_(c1, [i])].sum() for i in c1]))]
    labs = ["A" if x else "B" for x in a]
    return a, (silhouette(labs, sub) if 0 < a.sum() < n else 0.0)


def main():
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
    print(f"clips: Y={labels.count('y')} I={labels.count('i')}  (n small, single-session -> DIRECTIONAL)\n")

    db = {k.lower(): [np.frombuffer(b, "float32").reshape(-1, _FEAT_DIM) for b in v]
          for k, v in load_db(str(ROOT / "baby_state_learn.db")).items()}

    # ---- SLICES (advisor issue 3: does the cue extend past 20%?) ----
    def sl(m, lo, hi):
        n = len(m)
        s, e = int(n * lo), max(int(n * lo) + 1, int(n * hi))
        return m[s:e]
    print("SLICES  2-way LOO by frame window:")
    for name, (lo, hi) in (("0-20%", (0, .2)), ("0-40%", (0, .4)), ("0-60%", (0, .6)),
                           ("20-60%", (.2, .6)), ("40-100%", (.4, 1)), ("60-100%", (.6, 1))):
        D = pair_D([sl(m, lo, hi) for m in mats])
        print(f"    {name:8} LOO = {loo_acc(labels, D)*100:.1f}%")
    print()

    # ---- CLUSTER metrics on full-clip DTW (advisor issue 4: no Gaussian assumption) ----
    D = pair_D(mats)
    DD = D.copy(); np.fill_diagonal(DD, np.inf)
    pur = {lab: np.mean([labels[int(np.argmin(DD[i]))] == lab
                         for i in range(len(labels)) if labels[i] == lab]) for lab in ("y", "i")}
    print(f"CLUSTER  silhouette(Y|I, DTW) = {silhouette(labels, D):.3f}   "
          f"NN-purity: Y={pur['y']*100:.0f}%  I={pur['i']*100:.0f}%")
    a, sil_split = two_medoids(D, Yi)
    ga = [styles[Yi[k]] for k in range(len(Yi)) if a[k]]
    gb = [styles[Yi[k]] for k in range(len(Yi)) if not a[k]]
    print(f"YMODES   Y 2-medoid split: {ga} | {gb}   silhouette-of-split = {sil_split:.3f}"
          f"   ({'real substructure' if sil_split > 0.25 else 'weak/unclear at n=7'})\n")

    # ---- MATRIX (advisor issue 5: style as the hidden variable) ----
    toks = sorted(db)
    print("MATRIX  per-clip min-DTW to each ENROLLED class (rows=raw clips; * = nearest):")
    print("    clip        " + "".join(f"{t.upper():>7}" for t in toks) + "   nearest")
    order = ("normal", "low", "high", "quiet", "loud", "fast", "slow")
    for lab in ("y", "i"):
        for st in order:
            k = next((i for i in range(len(clips)) if labels[i] == lab and styles[i] == st), None)
            if k is None:
                continue
            ds = {t: min(fast_dtw(mats[k], tp) for tp in db[t]) for t in toks}
            near = min(ds, key=ds.get)
            row = "".join(f"{ds[t]:>6.1f}{'*' if t == near else ' '}" for t in toks)
            print(f"    {lab.upper()}:{st:8}{row}   -> {near.upper()}")
        print()
    print("ALL single-session n=7/class -> DIRECTIONAL (Rule 11/F008); 2nd session required to conclude.")


if __name__ == "__main__":
    main()
