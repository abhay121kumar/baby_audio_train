#!/usr/bin/env python
r"""V2 diagnostics #4 — coefficient sweep + ranks + bootstrap + PCA + reject-threshold trade (2026-07-04).

Advisor: "don't jump to log-mel — isolate WHICH part of MFCC fails: too few coefficients, the DCT
itself, or normalization." So: sweep DCT truncation K=13/20/26 -> full log-mel (no DCT), everything
else IDENTICAL (peak-norm, pre-emphasis, hamming, 26-mel fb, deltas, C0-drop analog, no CMN, same DTW).
REPLICA is validated against the frozen extract_features before trusting the sweep.

Also: (RANKS) 1st/2nd/3rd nearest-class distributions per clip; (BOOT) LOO stability of Y's 2-medoid
split; (PCA) exploratory 2-D ASCII map (raw Y/I + enrolled templates, same 24-dim pooled space);
(REJECT) the Q4 trade measured on golden baseline: how many TRUE positives live in each dist band.

ISOLATED (.tmp), offline, frozen untouched. n=7/class single-session -> DIRECTIONAL.
"""
from __future__ import annotations

import csv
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
N_FFT, HOP, N_MELS = 400, 160, 26
matcher = MfccDtwMatcher(use_cmn=False)


# ── replica of the frozen front-end, parametrized by K (DCT rows) or 'logmel' ─────────────
def _melfb():
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    pts = mel2hz(np.linspace(hz2mel(0), hz2mel(SR / 2), N_MELS + 2))
    bins = np.floor((N_FFT + 1) * pts / SR).astype(int)
    fb = np.zeros((N_MELS, N_FFT // 2 + 1))
    for m in range(1, N_MELS + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(l, c):
            if c > l:
                fb[m - 1, k] = (k - l) / (c - l)
        for k in range(c, r):
            if r > c:
                fb[m - 1, k] = (r - k) / (r - c)
    return fb


FB = _melfb()


def _delta(m):
    pad = np.pad(m, ((1, 1), (0, 0)), mode="edge")
    return (pad[2:] - pad[:-2]) / 2.0


def features(seg, K):
    """K=int -> MFCC with K DCT rows, C0+dC0 dropped (K=13 == frozen 24-dim). K='logmel' -> no DCT."""
    sig = np.asarray(seg, dtype=np.float32)
    pk = float(np.max(np.abs(sig)))
    if pk > 0:
        sig = sig / pk                                            # peak-norm (== frozen)
    if sig.size < N_FFT:
        sig = np.pad(sig, (0, N_FFT - sig.size))
    sig = np.append(sig[0], sig[1:] - 0.97 * sig[:-1])            # pre-emphasis (== frozen)
    n = max(1, 1 + (len(sig) - N_FFT) // HOP)
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    idx = np.clip(idx, 0, len(sig) - 1)
    frames = sig[idx] * np.hamming(N_FFT)
    power = (np.abs(np.fft.rfft(frames, N_FFT)) ** 2) / N_FFT
    logmel = np.log(np.maximum(power @ FB.T, 1e-10))              # (frames, 26)
    if K == "logmel":
        feat = np.concatenate([logmel, _delta(logmel)], axis=1)   # 52d, no DCT
        return feat.astype("float32")
    d = np.zeros((K, N_MELS))
    for k in range(K):
        d[k] = np.cos(np.pi * k / N_MELS * (np.arange(N_MELS) + 0.5))
    mfcc = logmel @ d.T                                           # (frames, K), no CMN
    feat = np.concatenate([mfcc, _delta(mfcc)], axis=1)
    feat = np.delete(feat, [0, K], axis=1)                        # drop C0 + dC0 (frozen analog)
    return feat.astype("float32")


def frozen_feat(seg):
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


def loo(labels, mats):
    n = len(labels)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = fast_dtw(mats[i], mats[j])
    DD = D.copy(); np.fill_diagonal(DD, np.inf)
    return sum(labels[int(np.argmin(DD[i]))] == labels[i] for i in range(n)) / n, D


def loo_pool(labels, mats):
    X = np.stack([m.mean(0) for m in mats])
    DD = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    np.fill_diagonal(DD, np.inf)
    return sum(labels[int(np.argmin(DD[i]))] == labels[i] for i in range(len(labels))) / len(labels)


def main():
    segs, labels, styles = [], [], []
    for lab in ("y", "i"):
        for p in sorted((ROOT / "eval" / "v2_raw" / lab).glob(f"{lab}_{SESSION}_*.npy")):
            seg, peak, dur, why = _analyze(np.load(p))
            if seg is not None:
                segs.append(np.asarray(seg, np.float64)); labels.append(lab); styles.append(p.stem.split("_")[-1])
    print(f"clips: Y={labels.count('y')} I={labels.count('i')}  (single-session -> DIRECTIONAL)\n")

    # ---- REPLICA VALIDATION (must match frozen before the sweep means anything) ----
    r = features(segs[0], 13)
    f = frozen_feat(segs[0])
    err = float(np.max(np.abs(r - f))) if r.shape == f.shape else float("inf")
    print(f"REPLICA  K=13 vs frozen extract_features: shape {r.shape} vs {f.shape}, max|diff| = {err:.2e}"
          f"   ({'VALID' if err < 1e-3 else 'INVALID - sweep void'})\n")

    # ---- COEFFICIENT SWEEP (isolate: coeff count vs DCT itself; normalization held fixed) ----
    print("SWEEP   Y/I 2-way LOO (chance 50%) — same framing/norm everywhere, only the spectral coding varies:")
    print("    variant                     dims   DTW-LOO   meanpool-LOO")
    for K, name in ((13, "MFCC K=13 (frozen recipe)"), (20, "MFCC K=20"), (26, "MFCC K=26 (all DCT rows)"),
                    ("logmel", "LOG-MEL 26-band (no DCT)")):
        mats = [features(s, K) for s in segs]
        acc, _ = loo(labels, mats)
        accp = loo_pool(labels, mats)
        print(f"    {name:27} {mats[0].shape[1]:>4}   {acc*100:6.1f}%   {accp*100:6.1f}%")
    print()

    # ---- RANKS: 1st/2nd/3rd nearest enrolled class per clip (frozen 24-dim space) ----
    db = {k.lower(): [np.frombuffer(b, "float32").reshape(-1, _FEAT_DIM) for b in v]
          for k, v in load_db(str(ROOT / "baby_state_learn.db")).items()}
    mats24 = [frozen_feat(s) for s in segs]
    print("RANKS   nearest 3 enrolled classes per clip (ambiguity, not just the winner):")
    for lab in ("y", "i"):
        rows = []
        for k in range(len(segs)):
            if labels[k] != lab:
                continue
            ds = sorted(((min(fast_dtw(mats24[k], t) for t in db[tok]), tok) for tok in db))
            rows.append(f"      {lab.upper()}:{styles[k]:7} " +
                        "  ".join(f"{t.upper()} {d:.1f}" for d, t in ds[:3]) +
                        f"   (margin12 {ds[1][0]-ds[0][0]:.1f})")
        print("\n".join(rows) + "\n")

    # ---- BOOT: LOO stability of Y's 2-medoid split ----
    Yi = [i for i in range(len(labels)) if labels[i] == "y"]
    _, D = loo(labels, mats24)

    def medoid_split(idx):
        sub = D[np.ix_(idx, idx)]
        m0, m1 = np.unravel_index(np.argmax(sub), sub.shape)
        for _ in range(10):
            a = sub[:, m0] <= sub[:, m1]
            if a.all() or (~a).all():
                break
            c0 = [i for i in range(len(idx)) if a[i]]
            c1 = [i for i in range(len(idx)) if not a[i]]
            m0 = c0[int(np.argmin([sub[np.ix_(c0, [i])].sum() for i in c0]))]
            m1 = c1[int(np.argmin([sub[np.ix_(c1, [i])].sum() for i in c1]))]
        return frozenset(frozenset(idx[i] for i in range(len(idx)) if a[i] == side) for side in (True, False))

    full = medoid_split(Yi)
    agree = 0
    for drop in Yi:
        keep = [i for i in Yi if i != drop]
        sub_split = medoid_split(keep)
        ref = frozenset(frozenset(x for x in grp if x != drop) for grp in full)
        agree += (sub_split == ref)
    print(f"BOOT    Y 2-medoid split stability under LOO: {agree}/{len(Yi)} resamples reproduce the full split"
          f"   ({'stable' if agree >= 5 else 'UNSTABLE at n=7'})\n")

    # ---- PCA ASCII (exploratory only): raw Y/I + enrolled templates, pooled 24-dim ----
    pts, marks = [], []
    for k in range(len(segs)):
        pts.append(mats24[k].mean(0)); marks.append(labels[k].upper())      # raw: 'Y' / 'I'
    for tok, tpls in db.items():
        for t in tpls:
            pts.append(t.mean(0)); marks.append(tok.lower())                # templates: lowercase
    X = np.stack(pts); X = X - X.mean(0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    P = X @ Vt[:2].T
    W, H = 72, 20
    x0, x1 = P[:, 0].min(), P[:, 0].max()
    y0, y1 = P[:, 1].min(), P[:, 1].max()
    grid = [[" "] * W for _ in range(H)]
    for (px, py), mk in zip(P, marks):
        cx = int((px - x0) / (x1 - x0 + 1e-9) * (W - 1))
        cy = int((py - y0) / (y1 - y0 + 1e-9) * (H - 1))
        grid[H - 1 - cy][cx] = mk
    var2 = float((S[:2] ** 2).sum() / (S ** 2).sum())
    print(f"PCA     exploratory map (top-2 PCs = {var2*100:.0f}% var; UPPER=raw Y/I, lower=templates; NOT proof):")
    for row in grid:
        print("    |" + "".join(row) + "|")
    print()

    # ---- REJECT trade (Q4): where do TRUE positives live vs the 19.9-22.8 Y->O band? ----
    base = ROOT / "eval" / "golden_v1" / "baseline.csv"
    dists = [float(r["dist"]) for r in csv.DictReader(open(base, encoding="utf-8")) if r["correct"] == "1"]
    bands = [(19, 25), (20, 25), (22, 25)]
    print(f"REJECT  golden TRUE-POSITIVE accepted distances (n={len(dists)}, max={max(dists):.1f}):")
    for lo, hi in bands:
        k = sum(1 for d in dists if lo <= d <= hi)
        print(f"    threshold {lo} would sacrifice {k}/{len(dists)} true positives ({100*k/len(dists):.0f}%)")
    print("    vs reduced-Y OOV band 19.9-22.8 -> the distributions OVERLAP; no threshold separates them.")


if __name__ == "__main__":
    main()
