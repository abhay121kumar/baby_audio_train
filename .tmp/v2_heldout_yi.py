#!/usr/bin/env python
r"""V2 diagnostics #7 — Y/I HELD-OUT replication across sessions (2026-07-04).

Two sessions now exist (s1=20260704-000150, s2=20260704-105511) -> the leakage-free tests every prior
"directional, single-session" finding was waiting for:
  A) HELD-OUT 2-way: classify s2 clips by 1-NN against s1 clips (and reverse) — does 85.7% replicate
     cross-session? Does DTW == mean-pool still hold?
  B) ENROLL-SIM: add s1's 7 Y clips as Y "templates" to the living pool -> (recall) are s2 Y clips
     recognized as Y? (safety) do s2 I clips stay I? (interference) do s1-Y templates steal GOLDEN clips
     (minDTW(golden clip -> s1 Y) < its baseline winning distance)? = the F010 joint-gate, cross-session.
  C) MANIFOLD replication: s2 Y clips' t = dI - dO, spearman vs duration/peak — does -0.86 replicate?

ISOLATED (.tmp), offline, frozen untouched. Caveat: golden baseline dists are vs the FROZEN db (the
living db scored identically 100/105 just now; dists may differ slightly -> approximate reference).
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

S1, S2 = "20260704-000150", "20260704-105511"
matcher = MfccDtwMatcher(use_cmn=False)


def feat(seg):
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


def load_session(sess):
    out = []
    for lab in ("y", "i"):
        for p in sorted((ROOT / "eval" / "v2_raw" / lab).glob(f"{lab}_{sess}_*.npy")):
            raw = np.load(p)
            seg, peak, dur, why = _analyze(raw)
            if seg is not None:
                out.append({"lab": lab, "style": p.stem.split("_")[-1], "m": feat(np.asarray(seg, np.float64)),
                            "dur": dur, "peak": float(np.max(np.abs(raw)))})
    return out


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    n = len(x)
    return float(1 - 6 * np.sum((rx - ry) ** 2) / (n * (n * n - 1)))


def main():
    s1 = load_session(S1)
    s2 = load_session(S2)
    db = {k.lower(): [np.frombuffer(b, "float32").reshape(-1, _FEAT_DIM) for b in v]
          for k, v in load_db(str(ROOT / "baby_state_learn.db")).items()}
    print(f"s1: Y={sum(c['lab']=='y' for c in s1)} I={sum(c['lab']=='i' for c in s1)}   "
          f"s2: Y={sum(c['lab']=='y' for c in s2)} I={sum(c['lab']=='i' for c in s2)}\n")

    # ---- A) HELD-OUT 2-way ----
    def heldout(train, test, pool_fn):
        ok = 0
        for q in test:
            best, who = np.inf, None
            for r in train:
                d = pool_fn(q, r)
                if d < best:
                    best, who = d, r["lab"]
            ok += (who == q["lab"])
        return ok / len(test)

    dtw_fn = lambda q, r: fast_dtw(q["m"], r["m"])
    pool_fn = lambda q, r: float(np.linalg.norm(q["m"].mean(0) - r["m"].mean(0)))
    print("A) HELD-OUT 2-way Y/I (1-NN, chance 50%):")
    print(f"    train s1 -> test s2:  DTW {heldout(s1, s2, dtw_fn)*100:.1f}%   mean-pool {heldout(s1, s2, pool_fn)*100:.1f}%")
    print(f"    train s2 -> test s1:  DTW {heldout(s2, s1, dtw_fn)*100:.1f}%   mean-pool {heldout(s2, s1, pool_fn)*100:.1f}%")
    print("    (prior same-session LOO was 85.7% both metrics)\n")

    # ---- B) ENROLL-SIM: living pool + s1-Y-as-templates ----
    ytpl = [c["m"] for c in s1 if c["lab"] == "y"]
    pool = {tok: tpls[:] for tok, tpls in db.items()}
    pool["y"] = ytpl
    print("B) ENROLL-SIM  (living A/E/I/O/U/W templates + s1's 7 Y clips as Y templates):")
    for lab in ("y", "i"):
        rows = []
        for q in [c for c in s2 if c["lab"] == lab]:
            ds = sorted(((min(fast_dtw(q["m"], t) for t in tpls), tok) for tok, tpls in pool.items()))
            rows.append((q["style"], ds[0][1], ds[0][0], ds[1][1], ds[1][0]))
        got = sum(1 for r in rows if r[1] == lab)
        print(f"    s2 {lab.upper()} -> {got}/{len(rows)} correct:")
        for st, w, d, w2, d2 in rows:
            print(f"        {lab.upper()}:{st:7} -> {w.upper()} {d:5.1f}   (2nd {w2.upper()} {d2:.1f})"
                  f"   {'OK' if w == lab else 'WRONG'}")
    # golden interference: does s1-Y steal any golden clip?
    gdir = ROOT / "eval" / "golden_v1"
    basel = {r["clip_id"]: r for r in csv.DictReader(open(gdir / "baseline.csv", encoding="utf-8"))}
    steals = []
    for cid, r in basel.items():
        if r["correct"] != "1":
            continue
        q = np.load(gdir / "clips" / f"{cid}.npy").astype("float32")
        dy = min(fast_dtw(q, t) for t in ytpl)
        if dy < float(r["dist"]):
            steals.append((cid, r["truth"], float(r["dist"]), round(dy, 1)))
    print(f"\n    GOLDEN INTERFERENCE: s1-Y templates steal {len(steals)}/{sum(1 for r in basel.values() if r['correct']=='1')} "
          f"golden clips (minDTW->Y < winning dist)")
    for cid, tr, dw, dy in steals[:12]:
        print(f"        {cid} (truth {tr.upper()}, won at {dw}) -> Y at {dy}")
    print("    (same-day Phase-1 gate: Y stole 8 golden I clips. Cross-session steal count is the fair test.)\n")

    # ---- C) MANIFOLD axis replication on s2 Y ----
    rows = []
    for q in [c for c in s2 if c["lab"] == "y"]:
        dI = min(fast_dtw(q["m"], t) for t in db["i"])
        dO = min(fast_dtw(q["m"], t) for t in db["o"])
        rows.append({"style": q["style"], "t": dI - dO, "dur": q["dur"], "peak": q["peak"]})
    rows.sort(key=lambda r: r["t"])
    print("C) MANIFOLD replication (s2 Y on the I<->O axis):")
    for r in rows:
        print(f"    Y:{r['style']:7} t={r['t']:+6.1f}  dur={r['dur']:.2f}s  peak={r['peak']:.3f}")
    t = np.array([r["t"] for r in rows])
    gaps = np.diff(np.sort(t))
    print(f"    largest-gap/spread = {gaps.max()/(t.max()-t.min()):.2f}   "
          f"spearman(t,dur) = {spearman(np.array([r['dur'] for r in rows]), t):+.2f}   "
          f"spearman(t,peak) = {spearman(np.array([r['peak'] for r in rows]), t):+.2f}")
    print("    (s1 was: gap 0.26 continuous; spearman(t,dur) = -0.86)")


if __name__ == "__main__":
    main()
