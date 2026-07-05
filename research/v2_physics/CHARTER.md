# V2 Physics Research Track — Charter (2026-07-05)

> Started at the user's direction after the formant probe (silhouette +0.042 MFCC -> +0.150 formant on
> Y/I) gave first evidence that a physics-of-production representation carries cues MFCC discards.
> User has committed/pushed production to a branch -> this track is safe to develop in isolation.

## The reframed question (user, verbatim intent)
NOT "how do we make ASR more accurate?" but **"what information exists in an acoustic interaction that
today's representation never captures — and what quantity stays INVARIANT when the same letter is spoken
differently?"** Observation -> find an invariant -> only THEN build math. Do not begin with the solution.

## ISOLATION CONTRACT (hard — protects the shipped product; Rules 11/13)
- **READS ONLY:** `eval/v2_raw/*.npy` (raw audio) + frozen primitives imported READ-ONLY
  (`enroll_letters._analyze` trim, `MfccDtwMatcher` for the MFCC baseline).
- **NEVER WRITES / EDITS / IMPORTS-INTO:** `core/domain/recognition.py`, `infrastructure/acoustic/__init__.py`,
  `scripts/enroll_letters.py`, `baby_state*.db`, `baby_state_learn.db`, `eval/golden_v1/`, `eval/hard_v1/`,
  any `scripts/` production file, the autonomous loop / learner.
- Nothing in production imports anything from `research/` -> the 272-test suite and the live loop are
  unaffected by anything here. All research output = `research/v2_physics/` files + `logs/research-*.log`.

## Assumption audit — split by WHAT WE CAN ACTUALLY FALSIFY with current data/hardware
| # | assumption in today's pipeline | fundamental or conventional? | testable NOW? |
|---|---|---|---|
| A1 | MFCC/FFT is the right basis | conventional (one basis of many) | **YES** (compare bases on our raw audio) |
| A2 | the waveform/spectrum is the primary object (vs the physical process that made it) | conventional | **YES** (source-filter/formant vs MFCC) |
| A3 | frame statistics capture identity (vs the TRAJECTORY / evolving state) | conventional | **YES** (trajectory features vs pooled) |
| A4 | uniform time sampling is the right time representation | conventional | partially (resample/event-rep in SW) |
| A5 | pressure at ONE point is sufficient | unknown | **NO** — needs multi-sensor hardware (parallel track) |
| A6 | voltage/pressure is the only useful sensor output | conventional | **NO** — needs non-pressure sensing (parallel track) |
| A7 | classification is the right objective | design choice | later (reframe once representation is settled) |

**Decision: attack A1/A2/A3 first — they are falsifiable THIS WEEK on the audio we already have, and the
formant probe already dented A1/A2. A5/A6 (richer sensing) are real but hardware-gated -> parked as a
separate future track, NOT this week.**

## ADMISSION RULE for a new representation (advisor, adopted 2026-07-05 — formalized)
A challenger may be added to the bench ONLY after the CURRENT winner answers all four:
1. Does it outperform the baseline? 2. WHY (which invariance)? 3. WHERE does it fail? 4. Are those
failures measured independently? (Formant cleared all four via exp03/exp04 -> cochlear/gammatone earned.)
Science advances by understanding, not leaderboard size.

## METRIC PHILOSOPHY (advisor, adopted)
- Weight STABILITY / geometry OVER raw accuracy: a 1% accuracy gap < a large stability gap (recognizers
  improve; bad geometry doesn't).
- DRIFT (Δ under nuisance) is necessary but NOT sufficient — movement is fine IF it stays in-class. The
  decisive metric is IDENTITY PRESERVATION: after a nuisance (or across sessions) does the nearest
  neighbor stay the SAME letter? (exp05 = cross-session identity preservation; the field-grade test.)
- Perturbations are honest PROXIES, labeled as such: "Gaussian-noise robustness" (not "noise"),
  "resample speed" (not "slow speech"), "hard-clip" (not "mic saturation"). Real variation > synthetic;
  a REAL slow/normal/fast recording (EXP-05+) beats interpolation.
- CLAIMS stay narrow: "on THIS speaker+session, representation R preserved more info / moved less" — never
  "identity is physics."

## First experiment (observational, no solution assumed): THE INVARIANCE TEST
For each candidate representation f, over the 7-letter × 7-rendition set (session 105511):
- within(L) = mean pairwise distance among the 7 renditions of letter L  (small = INVARIANT to rendition)
- between   = mean pairwise distance across different letters             (large = SEPARATES letters)
- **invariance ratio = between / within** (higher = the representation keeps what is constant about a
  letter while ignoring how it was said). This is the "find an invariant" step, applied as a measurement,
  not a classifier. Representations compared: MFCC (current) vs FORMANT (source-filter physics).
Success = a representation with a MATERIALLY higher invariance ratio than MFCC -> evidence that identity
lives in the physics, not the generic spectrum. Failure/tie = A2 not yet supported at the multi-letter
scale; revisit features. n=49, 1 speaker -> DIRECTIONAL (the comparison, not the absolute, is the result).
