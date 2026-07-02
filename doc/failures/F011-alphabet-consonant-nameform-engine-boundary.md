# F011 — Alphabet consonant / letter-name recognition: boundary of whole-clip DTW on vowel-tuned features (V1 scope decision)

**Status:** CLOSED for V1 (scope decided — letter-names deferred). The *technical* boundary is CONFIG-SCOPED
(not a blanket "engine impossible"); specific non-neural avenues remain OPEN/untested (see below).
**Decided:** 2026-07-01, after the F010 interference test + the coda-segmentation refutation (Q1/Q2/Q3).
Layer = product scope + architecture/representation.

## The boundary in one line
**This is a REPRESENTATION-configuration boundary, NOT an engine-class impossibility.** V1: locked and done.
V2 (if alphabet returns as a requirement): **attack REPRESENTATION first** — new captures + consonant-specific
features — **BEFORE escalating to neural/aligner approaches.** Neural is a last resort, not the assumed answer.

## Decision (what V1 does)
V1 ships recognition of **vowels (a/e/i/o/u) + globally-distinct whole tokens** — where whole-clip 24D MFCC+DTW
is proven excellent (golden 100/105, live #9 100% / #10 94.3%). **Alphabet letter-names are DEFERRED.**
- NO `family_id` schema change. NO multi-prototype pooling. NO scorer/feature/reject change.
- The LOCKED v3 vowel recognizer stays byte-for-byte untouched (Rule 11 / production isolation).
- The pure-phoneme-only multi-prototype POC is NOT built (see UX note).

## Proven DEAD paths (do NOT retry these)
1. **Naive multi-prototype whole-clip pool** — vowel-bearing name-forms STEAL cross-token queries.
   Golden 100->95; em/en stole E x3 + I x2 (`.tmp/xtoken_interference.py`). See [F010](F010-multiprototype-nameform-crosstoken-interference.md).
2. **Consonant-region / coda emphasis via delta-boundary detection** — refuted on real data
   (`.tmp/coda_segmentation_proof.py`): Q1 boundary undetectable (em/en frac 0.44 ±0.20 == pure-phoneme
   controls -> detector finds noise, not the /E/->coda transition); Q2 coda-only em/en LOO 0.88 < whole 0.94
   (cropping HURTS); Q3 coda-crop makes E->E (22.9) == E->em/en (22.9) (destroys E's own recognition).
3. **Adding the energy coefficient back** (keep C0, 26D) does NOT rescue consonants — em/en LOO 0.94->0.81
   (WORSE); mmm/nnn unchanged (1.00, but that is a 2-way vacuum). C0-drop was right for vowels AND not the
   consonant fix.

## What is NOT proven (honesty — do not over-claim)
This does NOT establish "only a neural aligner can work." It refutes ONE configuration:
whole-clip **min-DTW** over **24D vowel-tuned MFCC** (C1-12 + deltas, C0 dropped, peak-normalized).
**Untested non-neural avenues, deferred to a future dedicated investigation — ALL need NEW captures
(Rule 30: features-only, no raw audio stored, so they cannot be tested on existing clips):**
- **(a) Consonant-specific representation (the strong untested hypothesis):** the current features are
  vowel-optimized and discard exactly the consonant cues — keep energy/C0, add ZCR, spectral centroid,
  high-frequency band energy, LPC / formant / nasal-anti-formant features. Failure so far may be
  REPRESENTATION, not the DTW engine.
- **(b) Coarse utterance-family routing** (vowel / pure-phoneme / name-syllable via gross heuristics:
  voiced-energy distribution, duration, spectral variance, ZCR): removes cross-family interference (F010)
  but does NOT solve within-name discrimination (em vs en vs ef vs el...) -> depends on (a). NOT the
  earlier rejected per-letter router (that was circular); this is a coarse pre-classifier.

## Vacuum caveat (F008, applies to any future re-test)
2-way label-collapse LOO looks strong (em/en 0.94, mmm/nnn 1.00) but that is chance-50%. The real target is
~26 tokens with the dense /E/-onset name family (em/en/ef/el/es/ex...); F010 is where it actually breaks.
Judge any future consonant approach on the FULL golden pool, never a 2-token vacuum.

## UX note (why pure-phoneme-only is not worth building)
Humans spell using letter-NAMES ("em", "en", "ef", "el"), never phonemic hums ("mmm", "nnn"). A recognizer
that only supports pure-phoneme forms supports an interface no user will use -> product dead-end. So even
though pure-phoneme multi-prototype AVOIDS F010, it is not worth the schema/scorer/regression cost.

## 7-point
| # | | |
|---|---|---|
| 1 | log proof | F010 (100->95); coda Q1/Q2/Q3; C0-keep em/en 0.94->0.81; consonant-probe LOO 43-54% (4-way, noisy styles) |
| 2 | layer | product scope + architecture/representation |
| 3 | confidence | HIGH the *current config* fails for alphabet consonants; LOW that NO lightweight approach can (untested features/routing) |
| 4 | assumptions | vowel-tuned 24D features are the wrong representation for consonants (plausible, UNtested — Rule 30 blocks retro-test) |
| 5 | regression risk | ZERO — decision keeps V1 pristine, no code change |
| 6 | dependency | V2 alphabet effort needs NEW captures + a consonant-appropriate REPRESENTATION experiment FIRST; escalate to an aligner/neural encoder only if representation is exhausted |
| 7 | tradeoff | narrower V1 scope now vs a pristine, evidence-locked, high-accuracy V1; letter-names revisited deliberately in V2 |

## Lesson
Whole-clip MFCC+DTW is the right engine for vowels and globally-distinct tokens; it hit a real boundary on
fine-grained alphabet consonants / vowel-bearing letter-names WITH the current representation. "Prove the fix
before building it" (the coda-segmentation probe) turned a multi-week scorer build into a one-file refutation.
When resuming for V2: attack REPRESENTATION first (consonant features), not the engine; and never trust a
2-token vacuum result.

## History
- 2026-07-01: established after F010 (cross-token interference) + coda-segmentation refutation (Q1/Q2/Q3) +
  C0-keep test. V1 scope locked to vowels + distinct tokens; letter-names deferred to V2.
