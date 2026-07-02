# F010 — Naive multi-prototype (whole-clip shared pool) inflates cross-token confusion via vowel-bearing name-forms
**Status:** OPEN — blocks the naive multi-prototype POC. Layer = representation.
**Found:** 2026-07-01, cross-token interference test (`.tmp/xtoken_interference.py`) — the advisor's demanded test.

## Symptom
Adding a token's letter-NAME form (e.g. "em"=/E/+m, "en"=/E/+n) as whole-clip templates into the shared
min-DTW pool causes those templates to STEAL queries from acoustically-overlapping tokens — because the name
form embeds a vowel (/E/) that collides with vowel tokens and with the whole /E/-onset letter family
(ef, el, es, ex, em, en...).

## Evidence (log proof)
- Baseline: 105-clip vowel golden set vs locked vowel templates = **100/105**.
- Test: same golden set vs {vowel templates + M/N multi-prototypes (mmm+em, nnn+en, 24-dim)} = **95/105 (-5)**.
- **6 vowel clips classified as M/N**: E->N x3 (r6_e_high, r8_e_high, r8_e_quiet), I->N x2 (r7_i_low, r7_i_slow),
  A->M x1 (already-wrong). The E->N steals are the predicted /E/-collision (en carries /E/).
- The M/N templates are CROSS-SESSION vs the golden vowels (biases AGAINST stealing) yet still stole 5
  previously-correct queries -> interference is real and likely UNDERSTATED; worse at full /E/-family scale.

## Layer / confidence / assumptions
- **Layer:** representation — naive whole-clip multi-prototype pooling; root = whole-clip DTW on vowel-bearing
  name-forms (same class as the ee-family: spoken letter names share a vowel; the discriminative consonant is a
  small fraction).
- **Confidence:** HIGH the effect is real (measured on the real golden set; cross-session bias works against it).
- **Assumptions:** M/N vs vowel templates comparable enough to pool; golden E/I representative of the collision.

## Why the earlier "no cross-token harm" was wrong
That came from the M-vs-N VACUUM (chance 50%): with only M and N in the universe, "em" only competes with "en",
so it looked clean (1 cross-error). The vacuum HID the interference. The proper test (against other tokens)
shows it. (F008 lesson again: a result in a 2-item vacuum does not generalize.)

## Consequence / fix direction (not built)
- Pure-phoneme forms (mmm/nnn/sss, no vowel) = safe to multi-prototype.
- Letter-NAME forms (vowel-bearing) = do NOT pool as whole-clip templates with vowel tokens. Need
  consonant-region emphasis (onset/coda weighting) or a representation that down-weights the shared vowel,
  OR keep name-form recognition separate from the whole-clip vowel metric.
- **Naive shared-pool multi-prototype POC is BLOCKED until this is solved.**

## Fix direction (consonant-region emphasis) TESTED on data (2026-07-01, `.tmp/coda_segmentation_proof.py`) — REFUTED
Proved-before-building (user discipline). All three checks failed:
- **Q1 boundary detection** (argmax smoothed frame-delta): em/en boundary lands at frac **0.44 ±0.20** (mid-clip,
  high variance) — NOT the ~0.75 coda region — and pure mmm/nnn controls (NO vowel->coda boundary) look the SAME
  (0.45-0.59, peak/median ~2.3). => the detector finds NOISE, not a real transition. Lightweight NumPy
  frame-delta cannot locate the coda.
- **Q2 coda-only em-vs-en LOO 0.88 < whole-clip 0.94** -> cropping to the coda HURTS discrimination (the /m/-/n/
  coda is the subtle nasal-pair difference; the 43-54% pure-nasal LOO predicted this).
- **Q3 coda-crop on E:** E->E distance 15.7->22.9 == E->em/en 22.9 -> cropping DESTROYS E's own recognition
  (E has no coda), not just un-steals it.
- => consonant-region emphasis (variant B coda-crop) REFUTED; variants A (suffix-weight) + C (fusion) rely on
  the same two failed things (locate+emphasize coda; coda separating m/n) -> predicted to fail too.
  **Lightweight whole-clip MFCC+DTW is the wrong engine for vowel-bearing letter-NAMES (the ee-family limit);
  proper handling needs a phonetic aligner / neural model (out of V1 scope).**
- **PRAGMATIC PATH:** multi-prototype using PURE-PHONEME forms only (no vowel -> no collision), per acoustic
  class; treat vowel-bearing name-forms as beyond the current engine. Also: "pure-phoneme safe" is only
  demonstrated for the tested NASALS (M, N) — fricatives/plosives untested.

## Recurrence watch
Any multi-prototype / new-token integration: before keeping it, run the golden set (+ all enrolled letters)
WITH the new templates in the pool and confirm no net accuracy drop / no stealing of existing tokens.
