================================================================================
  PHASE I COMPLETE  —  Mathematical structure of finite-prototype speech recognition
================================================================================
Objective: identify the mathematical structure governing finite-prototype nearest-neighbor
speech recognition (single speaker, exploratory).

OUTCOMES
- Readout law ESTABLISHED (order statistics).
- Observable-state framework PROPOSED.
- First operator ATLAS constructed (region-aware).
- Initial physical subspaces identified.
- Generator law remains OPEN (by design).

Status is the FIRST VERSION of the framework — not "theory complete." Frameworks evolve; laws strengthen
or weaken under replication. (Discipline preserved: onset-crop, K-norm, TKEO, NCCF were all retracted on evidence.)

## Confidence table (honest)
| Layer            | Status    | Confidence      |
|------------------|-----------|-----------------|
| Readout law      | Strong    | High            |
| Observable atlas | Promising | Moderate        |
| Generator law    | Open      | Low (by design) |

## The three-level architecture
1. READOUT LAW (decision math): finite-prototype NN obeys P(min D <= d) = 1 - (1-F(d))^n. Speech-free order
   statistics. Explains min-vs-mean divergence, coverage's diminishing returns, lower-envelope geometry. (EXP-06)
2. OBSERVABLE STATE (physics of speech that influences recognition): theta = O[x(t)], a set of physical OPERATORS;
   ~6-7 effective independent coordinates (EXP-23); variance != discrimination; no strong global invariant -
   identity is MULTI-LOCAL (EXP-24).
3. GENERATOR LAW (production physics that produces the observables): OPEN.

## INVERTED ATLAS — OPERATOR -> FAMILIES (operator is primary; letters are experiments probing it)
Measured this phase (1 speaker); [PREDICTED] = Phase-II targets (unmeasured minimal pairs).
| Operator (physical)          | region  | families it dominates (measured)      | [predicted, Phase II] |
|------------------------------|---------|---------------------------------------|-----------------------|
| VOICING (source periodicity) | onset   | J/K (voi_rise 0.28-0.36; 86% vs 50%)  | [B/P, D/T, G/K, V/F, Z/S] |
| TURBULENCE (coda centroid)   | coda    | S/F (coda centroid AUC 0.90)          | [SH/CH, S/TH, F/TH]   |
| TRANSITION (onset-spectral/flux) | onset | Y/I (zcr/cen 0.28-0.31), W/U         | [other glides]        |
| RESONANCE (formant/centroid) | nucleus | A/E, U/O, A/U (cen 0.27-0.49)         | [all vowel pairs]     |
| NUISANCE (rate/pitch/loud/dur)| -      | dominates NOTHING (gauge)             | -                     |

## Established / Refuted / Open (the clean ledger)
ESTABLISHED: readout law; lower-envelope geometry; rate/pitch/loudness are gauges (3 methods: EXP-09/21/24);
  voicing separates J/K (86% vs 50%); coda-centroid separates S/F (AUC 0.90); ~6-7 coordinates; the 4 subspaces;
  variance != discrimination; identity is multi-local (no strong global invariant).
REFUTED (with proof): MFCC-is-just-bad; trajectory-alone; Koopman/linear-dynamics; rate-normalization;
  onset-crop (cross-session); onset-nucleus contrast; NCCF-auto-improves; TKEO for J/K; K-norm removes rate
  shape-deform; a single global identity invariant.
OPEN: generator law; cross-session voicing; cross-speaker atlas; whether the 6-7 dimensionality replicates;
  per-coordinate fusion (does each observable FIX multi-class placement? only J/K voicing tested, oracle 93%).

## Scope / honesty
All Phase-I results: 1 speaker, ~1-2 sessions, small n per family. Rung-1/2 OBSERVATIONS, not laws. Every atlas
cell = "on this data." The value is a coherent HIERARCHY + a region-aware operator atlas + a discipline that
retracts on evidence — NOT a new recognizer. Full record: RESULTS.md, ATLAS.md, THEORY_left_tail_envelope.md,
CHARTER.md, EXP-01..27.
