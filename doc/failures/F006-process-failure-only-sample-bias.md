# F006 — Concluding from failure-only samples (sample bias)
**Status:** LESSON (process)
**Occurred:** 2026-06-29 → 2026-06-30 (the mean-3 episode)

## What happened
We dumped the 7 WRONG queries from run #5 and re-scored only those under `min` vs `mean-3`. mean-3
"neutralized 5/7" → it looked like a strong, obvious fix. We nearly changed the core scorer on it.
The full-set re-score (run #6, all 35) then showed mean-3 = 0 recoveries, 2 regressions (see F005).

## Why it's a trap
If you select only failures and ask "does change X help here?", a more conservative/robust variant will
almost always look good — because you excluded all the cases where the current behaviour was right. You
measured failure-only accuracy, not system accuracy.

## Lesson (so we don't repeat it)
- Optimise SYSTEM-level accuracy (good + bad together), never failure-only accuracy.
- Any system-wide change (scorer, threshold, feature) must be validated on the FULL distribution before shipping.
- The `--dump-all` flag + `rescore_all.py` (with its recoveries-vs-regressions report) exist precisely to
  enforce this gate. Use them.

## Recurrence watch
Whenever a proposed change is justified by "look how it fixes these failures" — STOP and ask: what does it
do to the cases that currently pass? If that number isn't measured, the conclusion is not yet valid.

## History
- 2026-06-30: the user flagged this bias explicitly ("we optimize system-level accuracy, not failure-only");
  full-set re-score confirmed it. Recorded so we don't repeat it.
