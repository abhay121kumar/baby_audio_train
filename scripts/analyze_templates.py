r"""Offline template-PRECISION analyzer (read-only; NO recognition / DB / capture changes).

User insight (2026-06-28): a bad ATTRACTOR is NOT the same as a bad CAPTURE. `I:loud` recognises real
loud-I excellently (dist ~12) yet also catches loud-A / loud-E -> it has an oversized basin (high
recall, low precision). A flat distance gate is too naive. The right metric is SPECIFICITY:

  same_mean     = mean DTW distance from T to its OWN token's OTHER templates   (low = tight cluster)
  nearest_other = min DTW distance from T to ANY other token's template         (high = well separated)
  precision     = nearest_other - same_mean

NATURAL boundary at 0 (no invented threshold): precision < 0 means T is closer to a RIVAL class than
to its own siblings -> a dangerous attractor that will catch other letters' queries via min-scoring
(recognition.py:50). Sort worst-first; selectively re-capture only the negative-precision templates.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def template_precision(by_token, distance) -> list:
    """Pure: by_token={token:[(role,blob)]}, distance(a,b)->float. Returns per-template precision rows
    sorted worst (most negative) first. No vendor deps (distance injected)."""
    rows = []
    for token, tpls in by_token.items():
        for i, (role, blob) in enumerate(tpls):
            same = [distance(blob, b) for j, (_, b) in enumerate(tpls) if j != i]
            same_mean = sum(same) / len(same) if same else float("inf")
            others = [distance(blob, b) for ot, ots in by_token.items() if ot != token for _, b in ots]
            nearest_other = min(others) if others else float("inf")
            rows.append({
                "token": token, "role": role,
                "same_mean": round(same_mean, 1),
                "nearest_other": round(nearest_other, 1),
                "precision": round(nearest_other - same_mean, 1),
            })
    rows.sort(key=lambda r: r["precision"])
    return rows


def main() -> None:
    from infrastructure.acoustic import MfccDtwMatcher
    from storage.connection import SqliteDatabase
    from storage.repositories import AcousticMemoryRepo

    db = SqliteDatabase(str(ROOT / "baby_state.db"))
    conn = db.connection()
    ac = AcousticMemoryRepo(db.connection)
    m = MfccDtwMatcher(use_cmn=False)            # the vowel-stage matcher (CMN off)

    by_token = {}
    for (tok,) in conn.execute("SELECT DISTINCT token_id FROM acoustic_memory").fetchall():
        by_token[tok] = [(t.role, t.vector_blob) for t in ac.list_for_token(tok)]

    rows = template_precision(by_token, m.distance)
    print("TEMPLATE PRECISION  (specificity = nearest_other - same_mean; sorted worst-first)")
    print("  NEGATIVE = template is closer to a RIVAL class than its own siblings = dangerous attractor")
    print(f"  {'template':10} {'same_mean':>10} {'near_other':>11} {'precision':>10}   flag")
    for r in rows:
        flag = "DANGER (attractor)" if r["precision"] < 0 else ("watch" if r["precision"] < 3 else "ok")
        print(f"  {r['token'].upper() + ':' + r['role']:10} {r['same_mean']:>10} "
              f"{r['nearest_other']:>11} {r['precision']:>10}   {flag}")
    db.close()


if __name__ == "__main__":
    main()
