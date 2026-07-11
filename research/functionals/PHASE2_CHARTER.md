================================================================================
  PHASE II — Validation of the Observable-State Framework
================================================================================
Opened 2026-07-06. Phase II asks a DIFFERENT question than Phase I:
  NOT "what else can I compute?"  ->  "which parts of the framework SURVIVE independent evidence?"
Explicit rule: NO more same-dataset EXP-28+. Beyond Phase I, new computation on the same recording risks
discovering properties of THIS dataset, not of speech. Phase II changes the TYPE of work to REPLICATION.
Phase II is CAPTURE-GATED (needs new sessions/speakers) — it is not more single-session analysis.

## Replication targets (priority order)

### T1 — INTERNAL replication (highest priority; capture: same speaker, a DIFFERENT day)
Does a fresh session from the same speaker reproduce Phase I? PRE-REGISTERED predictions (falsifiable):
- Readout law: acc(k) fit by 1-(1-F)^n to ~<5 pt MAE (as EXP-06's 3.6).
- Operator atlas: dominant coordinate UNCHANGED per family — J/K->voicing, S/F->coda-centroid, Y/I->onset-spectral,
  vowels->formant.
- Effective dimensionality: participation ratio ~6-7 (within +-1.5 of 6.4).
- Nuisances: rate/pitch/loudness/duration remain low identity/nuisance ratio (gauge).
- Cross-session voicing (the owed confirmation): J/K voicing-rise DeltaR still beats MFCC (EXP-16 was 1-session).
FALSIFICATION: if a family's dominant coordinate CHANGES across sessions, that coordinate was a session artifact
(the onset-crop lesson applied to the atlas).

### T2 — CROSS-SPEAKER replication (the scientifically decisive one; capture: 2nd speaker)
Ask "does the ATLAS stay the same?" NOT "does accuracy stay high?" PRE-REGISTERED:
- J/K still ranks VOICING highest; vowels still rank RESONANCE highest; glides still rank TRANSITION highest;
  S/F still ranks TURBULENCE (coda centroid) highest.
If the operator RANKINGS survive a new vocal tract, the atlas describes speech production, not this speaker.

### T3 — CROSS-LANGUAGE replication (eventually; Hindi/Punjabi/English)
If different languages produce ~the same operator atlas (modulo phonemes), the atlas is about speech PHYSICS,
not English letters. Long-horizon.

## Paper outline (doubles as a GAP CHECKLIST — each section = evidence still owed)
1. Motivation
2. Readout law (order statistics)          [Phase I: strong]
3. Observable-state framework               [Phase I: proposed]
4. Operator atlas                           [Phase I: v1, 1 speaker -> needs T1/T2]
5. Physical subspaces                       [Phase I: 4 identified -> needs T1/T2]
6. Validation experiments                   [Phase II: T1/T2/T3 — mostly OPEN]
7. Open generator law                       [Open]

## Discipline (carry forward)
- Phase II TESTS the framework; it does NOT rescue or embellish it. A failed replication is a RESULT.
- Keep the retraction habit (onset-crop, TKEO, K-norm, NCCF all retracted on evidence).
- Ladder: Observation -> Hypothesis -> Replication (Phase II) -> Generalization -> Law. Most claims are at rung 2.
- Language: OBSERVABLE / OPERATOR, never "feature."

## Product divergence (unchanged)
Product stays conservative and separate: DTW + continual-learning loop + prototype management + L adoption.
No speculative science ships. Research (this track) may spend a long time proving one equation; product does not wait.

## RESULTS LOG
- P2-01 (2026-07-07) energy-cumulative PHASE-ANCHORED windows vs proportional (cross-session Y/I on v2_raw 2 days):
  energy-anchored onset 79% vs proportional 71% (+8pts) but still < whole-clip 86% -> phase-anchoring is
  directionally CORRECT (rate-invariant windows help where the window was mis-anchored) but does NOT rescue the
  Y/I onset observable (residual session-volatility, EXP-14/15). S/F coda centroid energy 0.88 vs proportional 0.90
  (no help; loud /s/ pushes the 80% boundary). VERDICT: real but modest method improvement; core findings intact
  (Y/I onset session-volatile; whole-clip best for Y/I; S/F coda-centroid ~0.90). Gated-architecture test (#1)
  NOT run (pre-committed: only if phase-anchoring clearly worked; it didn't reach usability). xi cross-session (#3)
  needs a Day-2 capture with enough SLOW renditions (deferred to a T1 capture).

## STATUS
- 2026-07-06: Phase I closed (PHASE1_COMPLETE.md). Phase II opened.
- 2026-07-07: P2-01 done (phase-anchoring: modest cross-session win, core findings intact). Next real work still =
  T1 internal replication (a different-day full session) + T2 second speaker — both CAPTURE-gated. No further
  same-dataset analysis warranted.
