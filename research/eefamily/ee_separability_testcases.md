# ee-family separability — TEST CASES: can Nexa hear B/C/D/E/G/P/T/V/Z on THIS voice?

**Question.** The 2026-07-11 corpus captured 63 clips (9 letters × 7 styles) of the /iː/ "ee-family"
(B C D E G P T V Z). The benchmark scored 6.3% — but that was OOV against a vowel-only DB (meaningless).
The real question: **on the user's own voice, are these 9 letters separable at all, and with what
representation?** Answered offline on the captured clips — the frozen recognizer is reused READ-ONLY
(Rule 11/13), nothing production touched.

**Failure lessons applied:** exp21/F008 VALIDATE the LOO harness on known-separable classes (vowels) before
trusting ee-family numbers + medians not one clip; F011/F015 the /iː/ body dominates the onset in whole-clip
DTW (expect low MFCC separability); F010 OOV letters get swallowed by vowels (measure it, don't assume);
Rule 16 runnable assertions, no garbage.

## Test cases (script asserts each; PASS/FAIL; exits non-zero if any fail)
| TC | Check | PASS |
|----|-------|------|
| A1 | METHOD VALIDATION: vowel LOO 1-NN accuracy (frozen MFCC+DTW) on a/e/i/o/u ≫ chance | > 0.60 (chance 0.20) — proves the harness+engine work before trusting ee numbers |
| A2 | data sanity | ≥ 6 usable clips for each of the 9 ee letters; chance = 1/9 |
| B1 | THE MEASUREMENT: ee-family 9-way LOO accuracy with frozen MFCC-24+DTW | finite + reported (value IS the finding; assert > chance to confirm *some* separability) |
| B2 | per-letter recall + confusion computed for all 9 letters | all 9 present in the confusion rows |
| C1 | OOV false-accept: ee-clips vs FROZEN vowel DB at reject=25 (the doc's Test B) | FAR > 0.80 (confirms letters swallowed as vowels, not rejected) |
| D1 | REPRESENTATION: consonant-aware static features (ZCR/centroid/hi-freq/flux/onset) 1-NN LOO vs MFCC-DTW | both computed + compared (which separates the family better — the "what representation" answer) |
| D2 | ONSET test: MFCC on the first 30% of the clip (onset) LOO vs whole-clip | both computed (does the discriminative info live in the onset?) |

## Pre-registered expectations (report honestly if refuted)
- A1 passes (engine works on vowels).
- B1: MFCC-24 whole-clip LOO on the ee-family is LOW (F011/F015 — /iː/ body dominates), likely well below the
  vowel number though above 1/9 chance.
- C1: FAR ≈ high (letters land inside the vowel accept region).
- D1/D2: consonant-aware and/or onset features SEPARATE the family better than whole-clip MFCC (physics: the
  identity is in the onset consonant burst/frication) — the evidence for the V2 representation direction.

## Expected answer
The ee-family is a real recognition wall on whole-clip vowel-tuned MFCC (identity is in the short onset the
metric dilutes), and it is swallowed as vowels OOV. Whether the letters are separable AT ALL on this voice —
and whether consonant-aware/onset features recover them — is what the LOO numbers decide. Isolated; frozen
engine untouched; result feeds the gated adoption path (staged DB → joint gate), never a direct edit.
