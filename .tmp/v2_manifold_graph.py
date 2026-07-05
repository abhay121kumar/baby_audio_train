#!/usr/bin/env python
r"""V2 diagnostics #5 — (A) Y: continuous manifold vs discrete modes; (B) letter neighborhood graph.

Advisor (2026-07-04): before committing to multi-prototype, test whether Y's variation is CONTINUOUS
(smooth manifold -> interpolation/metric-learning is the right family) or DISCRETE modes (-> prototypes).
Method: per Y clip, position on the I<->O axis t = minDTW(clip, I-templates) - minDTW(clip, O-templates);
correlate t against physical covariates (duration, peak/energy, F0) + gap-structure of sorted t.
n=7 -> Spearman significance needs |rho| >= 0.786 (p<0.05, two-tailed); below that = DIRECTIONAL.

(B) neighborhood graph: golden clips (a/e/i/o/u, 21 each) + enrolled W templates + raw Y clips, pooled
24-dim (proxy validated corr 0.884 earlier). Per letter: composition of top-3 nearest OTHER items ->
phonetic communities discovered by the metric, no phonetics told to the algorithm.

ISOLATED (.tmp), offline, frozen untouched.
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
matcher = MfccDtwMatcher(use_cmn=False)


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


def f0_autocorr(seg):
    """Median F0 (Hz) via frame autocorrelation, 75-300 Hz search band. Crude but adequate for vowels."""
    s = np.asarray(seg, dtype=np.float64)
    win, hop = 640, 320                                  # 40ms / 20ms
    lo, hi = SR // 300, SR // 75                         # lag bounds
    f0s = []
    for st in range(0, max(1, len(s) - win), hop):
        fr = s[st:st + win]
        fr = fr - fr.mean()
        if np.max(np.abs(fr)) < 1e-4:
            continue
        ac = np.correlate(fr, fr, "full")[win - 1:]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        seg_ac = ac[lo:hi]
        pk = int(np.argmax(seg_ac)) + lo
        if seg_ac.max() > 0.3:                           # voiced-ish
            f0s.append(SR / pk)
    return float(np.median(f0s)) if f0s else float("nan")


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    n = len(x)
    return float(1 - 6 * np.sum((rx - ry) ** 2) / (n * (n * n - 1)))


def main():
    db = {k.lower(): [np.frombuffer(b, "float32").reshape(-1, _FEAT_DIM) for b in v]
          for k, v in load_db(str(ROOT / "baby_state_learn.db")).items()}

    # ---- (A) MANIFOLD vs MODES on Y ----
    rows = []
    for p in sorted((ROOT / "eval" / "v2_raw" / "y").glob(f"y_{SESSION}_*.npy")):
        raw = np.load(p)
        seg, peak, dur, why = _analyze(raw)
        if seg is None:
            continue
        m = frozen_feat(np.asarray(seg, np.float64))
        dI = min(fast_dtw(m, t) for t in db["i"])
        dO = min(fast_dtw(m, t) for t in db["o"])
        rows.append({"style": p.stem.split("_")[-1], "dur": dur, "peak": float(np.max(np.abs(raw))),
                     "f0": f0_autocorr(seg), "dI": dI, "dO": dO, "t": dI - dO})
    rows.sort(key=lambda r: r["t"])
    print("A) Y on the I<->O axis   t = minDTW(->I) - minDTW(->O)   (negative = I-side, positive = O-side)")
    print("     style     dur(s)   peak    F0(Hz)     d->I    d->O       t")
    for r in rows:
        print(f"     {r['style']:8} {r['dur']:5.2f}  {r['peak']:6.3f}  {r['f0']:7.1f}   {r['dI']:6.1f}  {r['dO']:6.1f}  {r['t']:+7.1f}")
    t = np.array([r["t"] for r in rows])
    gaps = np.diff(t)
    spread = t.max() - t.min()
    print(f"\n   gap structure of sorted t: gaps = {[round(g,1) for g in gaps]}   largest/spread = {gaps.max()/spread:.2f}"
          f"   ({'DISCRETE-ish (one dominant gap)' if gaps.max()/spread > 0.45 else 'CONTINUOUS-ish (no dominant gap)'})")
    for cov in ("dur", "peak", "f0"):
        x = np.array([r[cov] for r in rows])
        if np.isnan(x).any():
            print(f"   spearman(t, {cov}) = n/a (NaN)")
            continue
        rho = spearman(x, t)
        print(f"   spearman(t, {cov}) = {rho:+.2f}   (|rho|>=0.786 for p<.05 at n=7 -> "
              f"{'significant' if abs(rho) >= 0.786 else 'directional only'})")
    print()

    # ---- (B) NEIGHBORHOOD GRAPH ----
    items, labs = [], []
    gdir = ROOT / "eval" / "golden_v1"
    for r in csv.DictReader(open(gdir / "manifest.csv", encoding="utf-8")):
        items.append(np.load(gdir / "clips" / f"{r['clip_id']}.npy").astype("float64").mean(0))
        labs.append(r["truth"])
    for tpl in db["w"]:
        items.append(tpl.astype("float64").mean(0)); labs.append("w")       # enrolled W templates
    for r_ in rows:
        pass
    for p in sorted((ROOT / "eval" / "v2_raw" / "y").glob(f"y_{SESSION}_*.npy")):
        seg, peak, dur, why = _analyze(np.load(p))
        if seg is not None:
            items.append(frozen_feat(np.asarray(seg, np.float64)).astype("float64").mean(0)); labs.append("y")
    X = np.stack(items)
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    np.fill_diagonal(D, np.inf)
    toks = sorted(set(labs))
    comp = {a: {b: 0 for b in toks} for a in toks}
    for i in range(len(labs)):
        for j in np.argsort(D[i])[:3]:                                       # top-3 neighbors
            comp[labs[i]][labs[int(j)]] += 1
    print("B) NEIGHBORHOOD GRAPH  (top-3 nearest items per clip; row = letter, % of its neighbor slots)")
    print("   (data: golden a/e/i/o/u x21 + enrolled W templates x{} + raw Y x{})".format(len(db['w']), labs.count('y')))
    print("          " + "".join(f"{b.upper():>6}" for b in toks))
    for a in toks:
        tot = sum(comp[a].values())
        print(f"     {a.upper():4} " + "".join(f"{100*comp[a][b]/tot:5.0f}%" for b in toks))
    print("\n   strongest cross-letter edges (>=10% of a letter's neighbor slots):")
    for a in toks:
        tot = sum(comp[a].values())
        for b in toks:
            if a != b and comp[a][b] / tot >= 0.10:
                print(f"     {a.upper()} -> {b.upper()}   {100*comp[a][b]/tot:.0f}%")
    print("\nCaveats: pooled-euclid proxy (corr .884 vs DTW); W items are TEMPLATES (guided capture), "
          "Y items raw (VAD-era session); n=7 for Y -> directional.")


if __name__ == "__main__":
    main()
