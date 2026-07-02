# F009 (= "FM6") — Production stability is TOKEN + FORM (+ metric) specific, NOT a family-wide rule
**Status:** OPEN — observation. Layer = HUMAN PRODUCTION / capture, NOT the recognizer.
**First seen:** M re-run (m-labelcollapse-20260701-082036).  **Revised:** N re-run (n-labelcollapse-20260701-085638).

## Symptom / corrected claim
The M run suggested "pure sustained phoneme (mmm) is less stable than the letter-name (em)." The N run
**REFUTED that family-wide generalization** — for N the letter-name was the less stable form. So the honest
claim is: **which pronunciation form is harder to produce depends on the specific token (and on which
stability metric you look at) — do NOT assume a family-wide rule.**

## Evidence (log proof)
- **M** (m-labelcollapse-20260701-082036): MMM **4/8 redos** (pos 13 took 3: 0.063/0.119/0.014→0.900; one too-short);
  EM **0 redos**. Stored peaks MMM 0.17–0.90 (range 0.73) vs EM 0.14–0.54 (range 0.40).  -> phoneme LESS stable.
- **N** (n-labelcollapse-20260701-085638): nnn **0 redos**, en **3 redos** -> **name LESS stable (opposite of M).**
  BUT metric-dependent: nnn peak range **0.77** (0.23–1.00) vs en range **0.29** (0.14–0.43) -> by volume-variance
  nnn is the *wider* one. So even within N the two stability metrics (redos vs peak-range) disagree.

## Layer / confidence / assumptions
- **Layer:** human production / capture (NOT recognizer).
- **Confidence:** MEDIUM that stability is token+form specific (2 tokens, opposite directions); n=8, single user/session.
- **Assumptions:** redos + peak variance reflect production stability (not a mic artifact); one user.

## Implication (why it matters)
Within-class variance can be a HUMAN production artifact, not a feature/scoring failure — check production
stability before blaming the algorithm. But do it PER TOKEN: pick the more-stable enrollment form case-by-case;
never apply "phoneme is unstable" (or the reverse) across a family. Multi-prototype enrollment should capture
BOTH forms per token regardless (NEXA must handle both — Rule 11).

## Recurrence watch (every consonant probe)
Log per-form redos AND peak range. Record which form is less stable per token; expect it to VARY by token.

## History
- 2026-07-01 M: phoneme (mmm) less stable by redos (4 vs 0) and peak range (0.73 vs 0.40).
- 2026-07-01 N: name (en) less stable by redos (3 vs 0); phoneme (nnn) wider by peak range (0.77 vs 0.29).
  -> family-wide "pure-phoneme unstable" claim REFUTED; reframed to token+form+metric specific.
