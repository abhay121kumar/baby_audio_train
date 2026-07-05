#!/usr/bin/env python
r"""RCA: which templates steal the dumped I renditions, and does removing Y's learned restore I? (2026-07-04)

Data: I-truth failure dumps from sessions 164507 + 182946 (MFCC features, Rule 30). Pools tested:
  FULL      = current living DB (Y: 5 enrolled + 3 learned; I: 7 enrolled + 4 learned after last sleep)
  -Ylearned = FULL minus the 3 y:learned templates
Per-clip: winner + winning template role under each pool -> per-template steal attribution.
Read-only; no DB changes.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from infrastructure.acoustic import MfccDtwMatcher, _FEAT_DIM  # noqa: E402
from storage.connection import SqliteDatabase  # noqa: E402
from storage.repositories import AcousticMemoryRepo  # noqa: E402

matcher = MfccDtwMatcher(use_cmn=False)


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
    conn = SqliteDatabase(str(ROOT / "baby_state_learn.db")).connection()
    ac = AcousticMemoryRepo(conn)
    toks = [r[0] for r in conn.execute("SELECT DISTINCT token_id FROM acoustic_memory").fetchall()]
    full = {t: [(x.template_id, x.role, np.frombuffer(x.vector_blob, "float32").reshape(-1, _FEAT_DIM))
                for x in ac.list_for_token(t)] for t in toks}
    print("Y templates:", [(tid, r) for tid, r, _ in full["y"]])
    print("I templates:", [(tid, r) for tid, r, _ in full["i"]])

    clips = []
    for sess in ("20260704-164507", "20260704-182946"):
        d = ROOT / "logs" / f"loop-debug-{sess}"
        for p in sorted(d.glob("wrong_*_i_*.npy")):
            clips.append((f"{sess[-6:]}:{p.stem.split('_')[1]}", np.load(p).astype("float64")))
    print(f"\nI-truth failure clips: {len(clips)}\n")

    def classify(q, pool):
        best = (np.inf, None, None)
        for t, tpls in pool.items():
            for tid, role, m in tpls:
                dd = fast_dtw(q, m)
                if dd < best[0]:
                    best = (dd, t, tid)
        return best

    thieves = {}
    flips = 0
    noY = {t: ([x for x in tpls if not (t == "y" and x[1] == "learned")]) for t, tpls in full.items()}
    rows_out = []
    for name, q in clips:
        d1, w1, tid1 = classify(q, full)
        d2, w2, tid2 = classify(q, noY)
        thieves[tid1] = thieves.get(tid1, 0) + (w1 != "i")
        flips += (w1 != "i" and w2 == "i")
        rows_out.append(f"  {name:12} FULL-> {w1.upper():2}({tid1.split(':')[-1][:12]}, {d1:.1f})"
                        f"   -Ylearned-> {w2.upper():2}({d2:.1f})")
    print("\n".join(rows_out))
    n_wrong_full = sum(1 for k, v in thieves.items() if v) and sum(v for v in thieves.values())
    print(f"\nsteal attribution (FULL pool): "
          + "  ".join(f"{tid.split(chr(58))[-1][:16]}x{v}" for tid, v in sorted(thieves.items(), key=lambda kv: -kv[1]) if v))
    still_wrong = sum(1 for name, q in clips if classify(q, noY)[1] != "i")
    print(f"removing the 3 y:learned: {flips} clips flip back to I; {still_wrong} stay wrong")


if __name__ == "__main__":
    main()
