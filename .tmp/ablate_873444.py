#!/usr/bin/env python
r"""CAUSAL ABLATION (advisor-demanded, 2026-07-04): remove ONLY u:learned-1783173873444 from the pool
AS IT EXISTED DURING session 211347 (created_ms < 21:13) and re-score:
  (a) the session's A->U failure dumps  -> do the 17 steals disappear, or does another U template win?
  (b) all U-truth hardset clips         -> the cost side: which U wins flip when the template is gone?
  (c) all U-truth golden clips          -> deterministic cost check.
One distance table per clip (59 DTW), both variants derived from it. Read-only."""
from __future__ import annotations

import csv
import datetime
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from infrastructure.acoustic import MfccDtwMatcher  # noqa: E402
from storage.connection import SqliteDatabase  # noqa: E402

SUSPECT = "u:learned-1783173873444"
matcher = MfccDtwMatcher(use_cmn=False)
conn = SqliteDatabase(str(ROOT / "baby_state_learn.db")).connection()
cutoff = datetime.datetime(2026, 7, 4, 21, 13).timestamp() * 1000
tpls = [(r[0], r[1], r[2]) for r in conn.execute(
    "SELECT template_id, token_id, vector_blob FROM acoustic_memory WHERE created_ms < ?", (cutoff,))]
print(f"session-time pool: {len(tpls)} templates (incl. {SUSPECT})")


def classify(blob, exclude=None):
    best = (float("inf"), None, None)
    second_tok = (float("inf"), None)
    per_tok = {}
    for tid, tok, b in tpls:
        if tid == exclude:
            continue
        d = matcher.distance(blob, b)
        if d < per_tok.get(tok, float("inf")):
            per_tok[tok] = d
        if d < best[0]:
            best = (d, tok, tid)
    ranked = sorted(per_tok.items(), key=lambda kv: kv[1])
    return best[1], best[0], best[2], ranked


print("\n(a) SESSION A->U FAILURE DUMPS  (with suspect -> without suspect)")
flips_to_a = other_u = other = 0
for p in sorted(ROOT.glob("logs/loop-debug-20260704-211347/wrong_*_a_u.npy")):
    blob = np.load(p).astype("float32").tobytes()
    w1, d1, tid1, _ = classify(blob)
    w2, d2, tid2, _ = classify(blob, exclude=SUSPECT)
    tag = "FLIPPED->A" if w2 == "a" else (f"still U via {tid2.split(':')[-1][:14]}" if w2 == "u" else f"-> {w2.upper()}")
    flips_to_a += (w2 == "a")
    other_u += (w2 == "u")
    other += (w2 not in ("a", "u"))
    print(f"  {p.stem:15} with: {w1.upper()} {d1:4.1f} ({tid1.split(':')[-1][:14]})   without: {w2.upper()} {d2:4.1f}  {tag}")
print(f"  => without the ONE template: {flips_to_a} flip to A, {other_u} still stolen by other U, {other} to other letters")

print("\n(b) U-TRUTH HARDSET CLIPS (cost side)")
changed = 0
with open(ROOT / "eval" / "hard_v1" / "manifest.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["truth"] != "u":
            continue
        blob = np.load(ROOT / "eval" / "hard_v1" / "clips" / f"{row['clip_id']}.npy").astype("float32").tobytes()
        w1, d1, tid1, _ = classify(blob)
        w2, d2, tid2, _ = classify(blob, exclude=SUSPECT)
        if w1 != w2:
            changed += 1
            print(f"  {row['clip_id']:28} {w1.upper()} -> {w2.upper()}   (was via {tid1.split(':')[-1][:14]})")
print(f"  => U-truth hardset winner changes: {changed}")

print("\n(c) U-TRUTH GOLDEN CLIPS (cost side)")
changed_g = 0
with open(ROOT / "eval" / "golden_v1" / "manifest.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["truth"] != "u":
            continue
        blob = np.load(ROOT / "eval" / "golden_v1" / "clips" / f"{row['clip_id']}.npy").astype("float32").tobytes()
        w1, d1, _, _ = classify(blob)
        w2, d2, _, _ = classify(blob, exclude=SUSPECT)
        if w1 != w2:
            changed_g += 1
            print(f"  {row['clip_id']:14} {w1.upper()} -> {w2.upper()}")
print(f"  => U-truth golden winner changes: {changed_g}")
