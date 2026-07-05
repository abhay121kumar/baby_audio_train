#!/usr/bin/env python
r"""Attribute the 2 golden steals to specific staged Y templates (read-only, 2026-07-04)."""
from __future__ import annotations

import csv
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
    conn = SqliteDatabase(str(ROOT / "baby_state_stage.db")).connection()
    ac = AcousticMemoryRepo(conn)
    ytpl = [(t.role, np.frombuffer(t.vector_blob, "float32").reshape(-1, _FEAT_DIM))
            for t in ac.list_for_token("y")]
    gdir = ROOT / "eval" / "golden_v1"
    basel = {r["clip_id"]: r for r in csv.DictReader(open(gdir / "baseline.csv", encoding="utf-8"))}
    for cid in ("r6_i_fast", "r8_i_slow"):
        q = np.load(gdir / "clips" / f"{cid}.npy").astype("float32")
        ds = sorted(((fast_dtw(q, m), role) for role, m in ytpl))
        won = float(basel[cid]["dist"])
        print(f"{cid}:  I won at {won}  |  Y templates: " +
              "  ".join(f"Y:{r} {d:.1f}" for d, r in ds[:3]) +
              f"   -> thief Y:{ds[0][1]} by margin {won - ds[0][0]:.1f}")


if __name__ == "__main__":
    main()
