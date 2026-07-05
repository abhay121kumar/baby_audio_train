# F016 — Template-recency bias: benchmarking minutes after training, in the same voice-state, is a biased protocol
**Status:** OPEN (protocol rule adopted; structural residue quantified). **Found:** 2026-07-04, the 52.4% Y/I/O benchmark.

## Symptom
Live benchmark y/i/o on the Y-staged pool (run 112644, ~7 minutes after Y's training in the same
sitting): **I collapsed to 1/7** (stolen by Y×3, W×2, O×1), Y 4/7, O 6/7 → 11/21 = 52.4%. An advisor
declared it "the definitive death certificate for whole-clip MFCC+DTW on glides."

## The contradiction that exposes the real mechanism
Three datasets, SAME pool (a7 e7 i9 o7 u9 w7 y5), radically different I results:
| queries | I result |
|---|---|
| golden (frozen, June 29-30 sessions) | **21/21** (gate PASS 100/105, run minutes earlier) |
| morning raw clips (105511, same day ~1h earlier, different sitting) | **5/7** (normal→A was already wrong pre-Y; Y cost exactly ONE: I:loud→Y) |
| midnight raw clips (000150) | **6/7** |
| live, same sitting as Y's training | **1/7** |
Identical pool; only the QUERY SESSION differs. → "Y/W structurally annihilated I" is REFUTED as the
global story. (`.tmp/v2_xsession_staging.py`, read-only.)

## Root cause (two factors, both real)
1. **TEMPLATE-RECENCY BIAS (dominant):** the pool has an age gradient — Y templates were minutes old
   (same voice-state as the queries), W one day, I/O/A/E/U four days. Min-DTW + per-sitting voice-state
   → fresh templates are acoustically "hot" for that sitting's renditions and win the contested ties.
   Thieves ordered by freshness: Y×3, W×2, O×1.
2. **Genuine I↔Y↔W crowding (residue, survives cross-session):** local-density at the failures shows two
   kinds — DENSE ties (I:normal→W: 6 templates within 2.0 DTW; I:quiet→W: 9 within 2.0; margins 0.0-1.3
   = argmin coin-flips, decision-policy territory) and SPARSE confident-wrongs (I:loud→Y:loud alone at
   19.3; Y:quiet→O decisive) = real geometry. Cross-session cost of Y's presence ≈ 1 I-clip per session,
   not 6. **Y:high→I in ALL THREE datasets** = a stable structural fact (squeaky Y loses the /w/ cue).

## Rules adopted
- **NEVER benchmark against templates trained in the same sitting** — leave a session gap (the live leg
  of the dual adoption gate must run in a DIFFERENT sitting than the training).
- When a benchmark collapses, FIRST re-score other sessions' stored queries against the same pool
  (structure vs session separation) before believing a structural story — this is the query-side twin of
  F008's template-side lesson.
- Advisor-2's LOCAL DENSITY metric (templates within Δ of the winner) adopted as a standard RCA tool:
  dense tie → decision-policy/UNCERTAIN handling; sparse confident-wrong → genuine geometry.

## Recovery confirmation + advisor-softened cause claim (run 113857, ~12 min later)
I recovered **1/7 -> 6/7** in the next run; I-to-own-template distances went 18-23 -> **12.8-16.2**
(healthy). This PROVES the collapse was **non-structural** (it disappeared with the pool unchanged).
It does NOT prove WHY: recency is SUPPORTED (thief-freshness ordering + the query-session controls);
alternates (mic placement, capture segmentation, recording quality, speaker rendition) are NOT excluded.
Keep the claim at that strength. Y adopted same day under governance (zero false-Y steals in that run —
a per-run fact, not "settled safety"; watch across future runs).

## What this does NOT excuse
The dense I/Y/W region is real (margins 0.0-1.3 live; ~1 cross-session steal per session each way) and
tightens as vocabulary grows. Whole-clip MFCC+DTW has no headroom in that region — the V2 representation
question stands. But the engine is NOT dead: same pool = golden 100/105 + cross-session I 5-6/7, Y 4-6/7,
O 7/7.
