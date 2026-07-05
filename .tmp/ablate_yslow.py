#!/usr/bin/env python
r"""Y<->I ABLATION (advisor's standard, 2026-07-05): remove ONLY the enrolled `y:slow` template from the
pool AS OF session 182946 (the 27x I->Y steal session) and re-score:
  (a) that session's I->Y failure dumps  -> flip to I (single-template cause) or move to other Y (cluster)?
  (b) Y-truth hardset clips              -> cost: winner-token changes?
Hypothesis A (representation overlap): steals redistribute to other Y templates.
Hypothesis B (single bad template): steals flip back to I at little cost.
One distance table per clip; both variants derived. Read-only."""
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

SUSPECT = "y:slow"
matcher = MfccDtwMatcher(use_cmn=False)
conn = SqliteDatabase(str(ROOT / "baby_state_learn.db")).connection()
cutoff = datetime.datetime(2026, 7, 4, 18, 29).timestamp() * 1000
tpls = [(r[0], r[1], r[2]) for r in conn.execute(
    "SELECT template_id, token_id, vector_blob FROM acoustic_memory WHERE created_ms < ?", (cutoff,))]
print(f"pool as of session 182946: {len(tpls)} templates (incl. {SUSPECT})")


def classify(blob, exclude=None):
    best = (float("inf"), None, None)
    for tid, tok, b in tpls:
        if tid == exclude:
            continue
        d = matcher.distance(blob, b)
        if d < best[0]:
            best = (d, tok, tid)
    return best[1], best[0], best[2]


print("\n(a) SESSION-182946 I->Y FAILURE DUMPS  (with y:slow -> without y:slow)")
flip_i = still_y = other = 0
for p in sorted(ROOT.glob("logs/loop-debug-20260704-182946/wrong_*_i_y.npy")):
    blob = np.load(p).astype("float32").tobytes()
    w1, d1, t1 = classify(blob)
    w2, d2, t2 = classify(blob, exclude=SUSPECT)
    if w2 == "i":
        flip_i += 1
        tag = "FLIPPED->I"
    elif w2 == "y":
        still_y += 1
        tag = f"still Y via {t2.split(':')[-1][:14]}"
    else:
        other += 1
        tag = f"-> {w2.upper()}"
    print(f"  {p.stem:15} with: {w1.upper()} {d1:4.1f} ({t1.split(':')[-1][:14]})   without: {w2.upper()} {d2:4.1f}  {tag}")
print(f"  => {flip_i} flip to I, {still_y} still stolen by OTHER Y templates, {other} to other letters")

print("\n(b) Y-TRUTH HARDSET CLIPS (cost side: winner-token changes when y:slow removed)")
changed = 0
total = 0
with open(ROOT / "eval" / "hard_v1" / "manifest.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["truth"] != "y":
            continue
        total += 1
        blob = np.load(ROOT / "eval" / "hard_v1" / "clips" / f"{row['clip_id']}.npy").astype("float32").tobytes()
        w1, d1, t1 = classify(blob)
        w2, d2, t2 = classify(blob, exclude=SUSPECT)
        if w1 != w2:
            changed += 1
            print(f"  {row['clip_id']:30} {w1.upper()} -> {w2.upper()}")
print(f"  => Y-truth hardset winner-token changes: {changed}/{total}")
