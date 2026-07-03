# F014 — Golden-set blindness: the gate measures HARM, not USEFULNESS (accepted != useful)
**Status:** FIXED at the measurement layer (HARDSET makes usefulness visible; validated cross-session)
**First seen:** Loop v1 stress session (loop-20260703-015350)   **Fixed:** follow-up session (loop-020920)

## Symptom
The golden gate KEPT all 7 learning candidates with `fixed=0, regressed=0, weighted 304->304` — memory was
written, yet the gate saw ZERO effect. An observer concluded "learning produces no measurable gain."

## Evidence + the refutation (both matter)
- Provenance (loop-learned-015350): 7/7 kept, all fixed=0/regressed=0. Golden's own 3 U->A failures
  (r7_u_low, r8_u_normal, r8_u_quiet) stayed wrong — the learned templates cover the USER'S CURRENT drifted-U
  renditions, not those months-old faint clips. => on golden, learning looks USELESS.
- **HELD-OUT re-score of the session's never-learned confident-wrong captures (the decisive test):**
  n16 (said U, frozen: A 14.7 / U 19.7) -> learn-DB hears **U 14.7** CORRECT;
  n17 (said U, frozen: A 14.9 / U 24.0 — deep-in-A, G4 refused to learn it) -> learn-DB **U 13.8** CORRECT
  via GENERALIZATION from the turn-15/18/19/35 boundary templates. (n22 dist 0.0 = its own template — trivial,
  excluded from claims.) => **learning WORKED precisely where golden is blind.**

## Root cause (the theorem)
The gate's criterion is `no T1 regression AND weighted non-decreasing` = a DO-NO-HARM constraint. A candidate
that fixes nothing golden can see passes identically to one that fixes real live failures. Golden = 105 clips
of ONE recording era's renditions; live failures are NEW renditions by construction (that's why they failed).
**candidate accepted != candidate useful — and equally, gate-invisible != useless.**

## Fix direction (measurement layer, NOT gate logic yet — F007: no new gate without provenance)
1. **HARDSET (`eval/hard_v1/`)**: promote every live wrong-capture (features only, Rule 30) into a frozen
   labeled eval asset. Grows every session. Seeded with n16+n17 (n22 excluded: contaminated — it IS a template).
2. **Loop now dumps EVERY mismatch capture** (was: confident-wrongs only) so uncertain wrongs also become
   hardset material.
3. **Consolidation reports Δhardset (report-only)** alongside the golden gate. Accumulate evidence first;
   deciding whether to REQUIRE Δhardset>0 for admission comes later (naive gating has a contamination loophole:
   same-session candidates are near-duplicates of hardset entries -> trivial improvement).

## Caveats (do not overclaim the win)
- n16/n17 are SAME-SESSION held-outs; the true product proof is NEXT-SESSION recognition of the same hard
  renditions (scheduled as the follow-up stress session on the learn-DB).
- U's region EXPANDED toward A (n16 now U 14.7 vs A 14.7 — margin ~0). Golden verified no A regressions
  (30 A clips), but live thin-margin A captures could now flip -> the follow-up session must also speak
  normal A's to test the flip side.

## Lesson
An eval set can only measure what it contains. A do-no-harm gate needs a companion USEFULNESS measure fed by
the system's own live failures — or learning progress is invisible (and skeptics wrongly conclude it's inert).

## History
- 2026-07-03 stress session: 7 kept/0 golden-visible; held-out n16+n17 FIXED -> theorem + refutation recorded.
- 2026-07-03 follow-up session (loop-020920): CROSS-SESSION validation — hardset 2/2, live U 6/6 at peaks
  0.15-0.37 (prior session 53%), A 4/4 (no steal), CW=0. Usefulness now measurable AND demonstrated ->
  status FIXED at the measurement layer. (Δhardset stays REPORT-ONLY; gating decision still open.)
