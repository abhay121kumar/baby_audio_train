#!/usr/bin/env python
r"""V2 diagnostics #6 — sampling density along Y's manifold vs the decision boundary (2026-07-04).

Advisor reframe: stop asking "how many prototypes?" — ask "how densely must the manifold be sampled so
interpolation error stays below the decision boundary?"

Method (n=7, DIRECTIONAL): order Y clips along the I<->O axis t; measure
  s_i   = DTW(y_i, y_{i+1})            consecutive spacing along the manifold
  r_k   = min over enrolled classes of minDTW(y_k -> class)   the rival distance at each sample
COVERAGE criterion per adjacent pair: a query landing between two samples is ~s_i/2 from its nearest Y
sample (manifold-local bound); it is claimed by Y iff s_i/2 < min(r_i, r_{i+1}). Also report spacing
uniformity (CV) — uniform spacing => prototype placement reduces to a sampling-density problem.

ISOLATED (.tmp), offline, frozen untouched.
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


def main():
    db = {k.lower(): [np.frombuffer(b, "float32").reshape(-1, _FEAT_DIM) for b in v]
          for k, v in load_db(str(ROOT / "baby_state_learn.db")).items()}
    clips = []
    for p in sorted((ROOT / "eval" / "v2_raw" / "y").glob(f"y_{SESSION}_*.npy")):
        seg, peak, dur, why = _analyze(np.load(p))
        if seg is None:
            continue
        m = frozen_feat(np.asarray(seg, np.float64))
        dI = min(fast_dtw(m, t) for t in db["i"])
        dO = min(fast_dtw(m, t) for t in db["o"])
        rival = min(min(fast_dtw(m, t) for t in db[tok]) for tok in db)
        clips.append({"style": p.stem.split("_")[-1], "m": m, "t": dI - dO, "rival": rival})
    clips.sort(key=lambda c: c["t"])

    print("DENSITY along Y's I<->O manifold (ordered by t; rival = nearest enrolled class distance)")
    print("     sample     t       rival r_k")
    for c in clips:
        print(f"     Y:{c['style']:8} {c['t']:+6.1f}   {c['rival']:5.1f}")
    print()
    print("     adjacent pair          spacing s   s/2   min(r_i,r_i+1)   covered? (s/2 < r)")
    spac = []
    covered = 0
    for a, b in zip(clips, clips[1:]):
        s = fast_dtw(a["m"], b["m"])
        spac.append(s)
        r = min(a["rival"], b["rival"])
        ok = s / 2 < r
        covered += ok
        print(f"     {a['style']:8}->{b['style']:8}   {s:7.1f}  {s/2:5.1f}   {r:8.1f}         {'YES' if ok else 'NO'}")
    spac = np.array(spac)
    print(f"\n     spacing: mean {spac.mean():.1f}  std {spac.std():.1f}  CV {spac.std()/spac.mean():.2f}"
          f"   ({'roughly uniform -> density IS the design variable' if spac.std()/spac.mean() < 0.35 else 'non-uniform -> local refinement needed'})")
    print(f"     coverage at CURRENT sampling (7 pts): {covered}/{len(spac)} adjacent gaps satisfy s/2 < rival")
    print(f"     => if Y were enrolled with THESE 7 samples, the manifold-local bound predicts the region")
    print(f"        between covered pairs is claimed by Y; uncovered gaps need a sample in between.")
    print("\nCaveats: s/2 is a manifold-LOCAL bound (assumes the query lies near the sampled curve);")
    print("rival distances measured against the CURRENT 6-letter pool -> shrink as vocabulary grows;")
    print("n=7 single session -> DIRECTIONAL (F008).")


if __name__ == "__main__":
    main()
