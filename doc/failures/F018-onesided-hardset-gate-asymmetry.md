# F018 — One-sided hardset = one-sided protection: the gate defended the newcomer's territory while the working letter's losses were invisible
**Status:** FIXED (2026-07-04). **Found:** user comparison of loop-160808 vs -164507 vs -182946 ("what was working is getting affected by the new changes; you are not preserving what works").

## Symptom (actual log files, compared line by line)
| session | I | Y | note |
|---|---|---|---|
| loop-160808 (Y enrolled, NO Y learned) | **4/4** | 7/12 | I healthy |
| loop-164507 (+2 Y learned) | 3/20 | 13/16 | I collapsing |
| loop-182946 (+3 Y learned) | **7/35 (heard Y ×27)** | 8/8 | I broken live |
Meanwhile 182946's consolidation DISCARDED 4 of the user's I-defense corrections (`hardset 5->4` — they
would steal h2_y clips), while Y's live steals of I were invisible to every gate.

## Root cause (measured, `.tmp/i_steal_rca.py` on 47 dumped I-failures)
1. **Hardset composition asymmetry:** the hardset held Y-boundary + U clips but ZERO I clips, because
   failure promotion was MANUAL and one-time (160808 only; 164507's I->Y dumps never promoted). G6
   therefore protected Y's contested-zone flags and blocked I's defenders — structural favoritism for
   whoever got promoted first. Golden couldn't help (its I clips are other-session renditions, unstolen).
2. **The dominant live thief is `Y:slow` — an ENROLLED, adoption-gate-clean template (11/47 steals), not
   the learned ones** (removing all y:learned flips only 4-5 clips; 18 stay stolen). Adoption's golden
   gate could not see live-I harm (same blindness).
3. **The learner actually DID defend I:** 182946's sleep kept 4 I templates that fix ~24 of that
   session's own 28 I-failures (held-out vs the dumps) — the live 7/35 ran on PRE-sleep memory. The
   self-correction mechanism works; the protection bookkeeping was one-sided.
4. Contamination detail: 4 dump clips matched a template at distance 0.0 (they ARE the kept templates)
   — such clips must never enter the hardset (n22 rule).

## Fix (shipped; 266 tests pass)
- **`promote_failures()` in loop_learning + called AUTOMATICALLY at every sleep** (after consolidation):
  all of a session's mismatch dumps enter the hardset — noise/OOV truths skipped, kept-turn captures
  skipped (contamination), idempotent. Manual promotion is abolished (it caused the asymmetry).
- **Backfill:** 164507 (+30) and 182946 (+24, excluding the 4 template-clips) promoted -> hardset = 66
  clips, baseline 28/66. Open families quantified: **I->Y ×21** (the Y:slow contested zone), U->E ×10,
  W->O ×2, U->A ×2, A->E, I->O, Y->I ×1 each.
- **NO template surgery:** y:learned kept (they hold the 3 h2_y wins; removal trades ~4 I clips for 3 Y
  clips = net ~zero, F007/L4 says the drain moves); `Y:slow` kept (it is ALSO Y's workhorse — it won most
  of Y's correct trials). The contested zone is now mediated BY THE GATE: both classes' proven clips are
  guarded, both classes' open clips are creditable targets.

## What remains true (the ceiling, not a bug)
The Y/I border cannot belong to both letters under whole-clip MFCC+DTW (measured three ways now). With
symmetric protection the arms race freezes into a bounded equilibrium: proven wins are locked, contested
clips stay open until V2 representation separates the classes. Expect I to recover next session (its 4
fresh defenders + 10 gated keeps), Y to give back some boundary renditions, and BOTH to stop regressing.

## Lessons
- **Protection follows measurement: a class is only as safe as its representation in the gated eval set.**
  Growing the eval set must be automatic and symmetric, never manual/selective.
- An adoption gate that only replays old sessions (golden) cannot see live-session harm; the hardset,
  fed per-session, is the live-harm ledger.
- Watch item: consolidation cost grows with the hardset (~66 clips ≈ +8-10s per candidate on top of
  golden's ~18s). Revisit (tiering/sampling) past ~100 clips.
