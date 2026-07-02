# Vowel training run #1 — corrected, evidence-based analysis (2026-06-28)

> Log: logs/train-20260628-173213.log. All claims below are backed by DB queries / experiments,
> not intuition. Saved on E: per Rule 1. No code changed during this analysis.

## Outcome
All 5 vowels "locked" (A/I/O/U 7/7, E 6/7) — but with weak evidence:
- **First-try pass: 29/35 (83%)** (A 7/7, O 6/7, U 6/7, E 5/7, I 5/7)
- **Retry-pass (template adapted to the rendition): 5** (E:normal, I:loud, I:slow, O:loud, U:quiet)
- **Hard fail: 1** (E:fast, heard A/M)
- **Verdict: Path B is PROMISING but NOT proven robust** (not "validated").

## Proven (data)
1. **M contamination — PROVEN.** `SELECT token_id,COUNT(*)`: a/e/i/o/u=7 each, **m=5** (old A/M/O-era
   roles, version 2, never deleted). `load_all()` -> `['a','e','i','m','o','u']` so M competes in every
   vowel test (it won E:fast once). Cause: Phase-1 clears only the vowel being trained, not M.
2. **Margin gate (>=2-3) — DISPROVEN, retracted.** Correct decisions have margins as low as 0.2/0.8/0.9;
   wrong decisions have margins up to **7.7** (E:fast->A) and 4.3 (U:quiet->E) — *confidently wrong*.
   Distributions overlap; a margin gate would reject ~14 correct decisions while letting 3 confident-wrong
   through. Confidence cannot fix confident-wrong. (Keep the existing reject-on-abs-distance>35; it
   correctly rejected the bad E:normal capture at 49.6.)
3. **Peak-normalization — NOT a factor (experiment).** WITH vs WITHOUT peak-norm gave BYTE-IDENTICAL
   recognition (cross-loudness 2/5 both; same-loudness 5/5 both). Reason: **CMN already removes the mean/
   loudness**, making peak-norm redundant. Removing it would not help. (CMN/C0 — not peak-norm — is the
   real loudness lever; tested separately.)

## Root-cause hierarchy (by evidence strength)
1. **Loudness mismatch + noise (very high).** Synthetic experiment: SAME loudness = **5/5**, CROSS
   loudness (loud template, quiet+noise query) = **2/5** — everything collapses to one central vowel.
   This is the strongest signal. Fix = matched-loudness (per-style) templates so a quiet query has a
   quiet template to match (min-distance) = exactly Path B.
2. **E<->A structural overlap (very high).** E is weakest; E:fast fails confidently (->A, margin 7.7).
   Not threshold-related — feature-space overlap. A is a "central attractor" (runner-up for most vowels).
3. **M contamination (proven).** Pollutes results, not the root of everything.

## HONEST BENCHMARK (run #4, 2026-06-28) — CMN-off + S1 + S2, fixed templates, no writes/retries
- **First-pass accuracy = 32/35 = 91.4%.** Margin dist: min 0.3 / p25 4.2 / median 5.9 / p75 7.8 / max 16.7.
- Confusion matrix:
```
        A   E   I   O   U
   A    6   0   0   0   1     (A:quiet -> U : 39.6 > reject 35, too-quiet capture, NOT acoustic)
   E    1   6   0   0   0     (E:slow  -> A : margin 0.6, acoustic E<->A)
   I    0   0   7   0   0
   O    0   0   0   6   1     (O:slow  -> U : margin 0.3, acoustic O<->U)
   U    0   0   0   0   7
```
- **Pattern = exactly the predicted adjacent pairs (E<->A, O<->U) + one bad capture. NOT random chaos -> pipeline is SOUND** (a chaos pattern like A->O/E->U/I->O would have signalled a pipeline bug).
- **SLOW is the weakest style** (2 of 3 misses are slow; drawn-out vowel drifts to the adjacent vowel). The 3rd miss is a too-quiet A:quiet capture (capture quality, not recognition).
- The training-flagged poor templates (I:loud 23.9/0.9, U:high 32.2/0.1) caused **zero** benchmark failures (I & U = 7/7) — dormant, not harmful this round.
- vs user observational targets: accuracy >=90% **MET (91.4%)**; median margin >=6 ~met (**5.9**); min margin >1 **not met (0.3** = the two slow misses).
- `main() --benchmark` entry + typed slip-detection now exercised on real hardware (the integration gap is closed).

## BENCHMARK RUNS TRACKER (collecting 3-5 for stable metrics; same CMN-off+S1+S2 templates)
| run | accuracy | median margin | min | fragile (m<1/m<2/d>25) | per-letter | misses |
|-----|----------|---------------|-----|------------------------|------------|--------|
| #1 (213313) | 32/35 = **91.4%** | 5.9 | 0.3 | – | A6 E6 I7 O6 U7 | E:slow->A, O:slow->U, A:quiet->U(reject) |
| #2 (220835) | 29/35 = **82.9%** | 6.6 | 0.1 | 1/2/1 | A4 E5 I6 O7 U7 | A:high->I, A:quiet->A(reject 53.4), A:slow->U, E:low->U, E:slow->U, I:low->U |
| #3 (222737) | 31/35 = **88.6%** | 4.9 | 0.2 | 1/2/0 | A5 E5 I7 O7 U7 | A:high->I, A:loud->I, E:loud->I (**all via I:loud**), E:low->reject(51.6 via E:slow) — **wrong-by-template: I:loud x3, E:slow x1** |

| #4 | 32/35 = **91.4%** | 5.1 | 0.1 | U:high 0c/1w risk4.7, O:slow 1c/1w risk1.9, U:quiet 2c/1w risk0.0 | A7 E7 I5 O7 U6 | I:low->U:high (capture level 0.0231 = ABNORMAL, 7-25x below other I), I:slow->U:quiet (margin 0.1), U:quiet->O:slow — **I:loud caused 0 wrongs (did NOT recur)** |
| #5 (233025) | 28/35 = **80.0%** | 6.8 | 0.2 | 1/3/1 | A4 E6 I5 O7 U6 | A:quiet->E, A:fast->I, A:slow->U:high, E:slow->O, I:low->U:high, I:slow->O, U:low->reject(43.4) — **first run WITH 4-stage wrong-query dump** |

## RUN #5 WRONG-QUERY DUMP — front-end vs matcher, ANSWERED with real data (2026-06-29)
> Dump: logs/debug-20260629-233025/wrong-dumps.log (+ wrong-mfcc/*.npy, features only, Rule 30).
> The instrument computes per-class mean distance and a verdict: FRONT-END (heard class closer on
> avg -> features collapsed) vs MATCHER (prompted class closer on avg -> a single outlier won via min).

**Verdicts (7 wrongs): MATCHER x3, FRONT-END x4.**
- **MATCHER x3** = prompted class was closer ON AVERAGE, but one foreign template won via `min`-scoring:
  - `A:quiet->E` (A mean 18.6 < E 20.5; E:slow 16.4 beat A:quiet 16.5 by **0.1**)
  - `A:fast->I`  (A mean 26.9 < I 29.7; I:fast 19.5 beat A's best 23.9)
  - `I:low->U`   (I mean 46.4 < U 49.0; **U:high 23.9** sat 13 pts below I's own best 36.9 — the textbook outlier-steal)
- **FRONT-END x4** = features genuinely landed in the wrong class; capture often near-dead:
  - `A:slow->U:high` (peak **0.035**/0.21s near-dead; A 56.7 ~ U 56.3, whole table garbage)
  - `E:slow->O` (E 39.5 > O 38.5, real E<->O/U drift)
  - `I:slow->O` (HEALTHY 0.43/0.79s capture, real slow-vowel->back-vowel drift — the hard case)
  - `U:low->reject` (0.21s short; whole table garbage, correctly rejected at 43.4)
- **U:high is NOT a uniform villain (Q4):** of its 3 wrongs, ONE is matcher-steal (I:low) and TWO are
  front-end collapse where U:high is merely nearest-in-rubble. Recapturing U:high fixes <=1 of 3.

**OFFLINE RE-SCORE EXPERIMENT (.tmp/rescore_wrongs.py, read-only; reconstructs each .npy query, scores
vs real DB templates under min/mean2/mean3/median/trimmed):**
```
query     prompt   min        mean3
a_quiet   A        ->E 16.4   A  17  ✓ fixed
a_fast    A        ->I 19.5   A  24  ✓ fixed
i_low     I        ->U 23.9   I (rej 40) — stops mis-firing to U
a_slow    A        ->U 27.7   U (rej 47) — near-dead, safely refused
u_low     U        rej 43.4   rej       — unchanged
e_slow    E        ->O 24.0   ->O       — unchanged (true drift)
i_slow    I        ->O 27.9   ->O       — unchanged (true drift)
correct          0/7        2/7
```
- `min` = the WORST scorer (0 correct, 5 confident-wrong, 2 reject). `mean-3` = 2 correct, 2 confident-
  wrong, 3 reject. **mean-3 turns 5 confident-wrongs into {2 correct, 3 SAFE rejects}.** The 2 it leaves
  wrong are EXACTLY the 2 FRONT-END acoustic-drift cases (e_slow, i_slow) — unfixable by scoring.
- **CONCLUSION (measured, corrects my earlier "min-score minor"):** min-scoring is a TOP-TIER cause
  (3/7), fully scoring-fixable with NO re-enrollment/template surgery. Averaging also neutralizes both
  U:high front-end steals WITHOUT touching the template -> **scoring change >> U:high recapture.**
- **REVISED CONFIDENCE (measured): min-scoring/architecture ~40% · front-end ~40% (half = near-dead-
  capture/segmentation, half = true slow-vowel drift) · bad-templates ~20% (mostly a symptom).**
- **GATE before any recognition.py change:** these 7 are only the FAILURES. Must prove `mean-3 >= min`
  on the 28 currently-correct queries too. NEXT EXPERIMENT: one benchmark run that dumps ALL 35 query
  MFCCs (debug flag, features only), then offline re-score the full set min vs mean-3. Only if no
  regression do we switch the aggregator in core/domain/recognition.py.

## RUN #6 (235717) = STEP-1 SCORER GATE RESOLVED -> KEEP `min` (2026-06-30, --dump-all, all 35 dumped)
> Live 31/35 = 88.6%. Confusion: A6(1->U) E7 I7 O5(2->U) U7. ALL errors -> U; U:high 4c/3w false-rate 43%.
> The full-set offline re-score (.tmp/rescore_all.py) faithfully reproduced live `min`=31/35 (validates the harness).

**FULL-SET RE-SCORE (all 35, recoveries vs regressions vs `min`):**
```
rule      correct/35   recoveries   REGRESSIONS
min       31           -            -
mean2     29           0            2   (i_low, u_slow)
mean3     29           0            2   (i_low, u_slow)
median    23           0            8
trimmed   25           0            6
```
- **`min` is the BEST scorer on the full distribution. Every alternative is strictly worse: 0 recoveries,
  2-8 regressions. mean-3 fixes NOTHING the live run got wrong and breaks 2 it got right.**
- **This REVERSES the run #5 failure-only finding** (where mean-3 "neutralized 5/7"). That was a BIASED
  SAMPLE — selecting only failures guarantees robust scoring looks good. The user predicted this exact
  trap ("we optimize system-level accuracy, not failure-only accuracy"). Measured on all 35, the bias
  vanishes. **RETRACTS "min-scoring is a top-tier cause / scoring change >> recapture."**
- **WHY min is correct here:** per-style templates are deliberately diverse (Q1: styles organize by energy,
  not one cluster), so a token's MEAN distance is inflated by its far styles. `min` is the right aggregator
  for diverse per-style memory; averaging punishes the diversity. The "MATCHER" verdict ("prompted class
  closer on average") is therefore MISLEADING when distances are large — averaging over 7 diverse styles
  is not the right comparison, and the re-score proves it.
- **STEP-1 VERDICT: do NOT touch `core/domain/recognition.py`. The scorer is exonerated by measurement.**

**RUN #6 wrong-trial verdicts + the REAL pattern (every wrong = a DEGRADED CAPTURE):**
- `A:low->U`  MATCHER-label, but peak **0.032** (near-dead, ~0.006 raw), 0.25s; A 50.7 ~ U 54.3 (all garbage).
- `I:slow->I (rejected 75)` FRONT-END; peak **0.73 LOUD** but dur **0.19s** -> slow vowel CHOPPED to a fragment
  -> features garbage (75) -> rejected. Segmentation chops slow vowels REGARDLESS of loudness (gap-break,
  not just faintness). The cleanest in-code proof of the segmentation bug yet.
- `O:loud->U` FRONT-END; peak **0.085** (faint despite "loud" -> AGC/compression), 0.37s; U genuinely closer.
- `O:slow->U` MATCHER-label, but peak **0.026** (near-dead), 0.22s; O 61.6 ~ U 63.7 (all garbage).
- **PATTERN: 3 of 4 wrongs are FAINT captures (peak < 0.09 gained); the 4th is a loud vowel chopped to 0.19s.
  ALL sink to U via U:high — U:high is the SINK degraded queries fall into, not a poisoned template.** The
  averaging re-score confirms it: scoring can't fix faint/garbage features (0 recoveries).
- **CONSOLIDATED MEASURED CAUSE SPLIT (post Step-1):** front-end calibration (faint captures) + segmentation
  (chopping) **~80%** · true acoustic drift **~15%** (rare; needs a HEALTHY+well-segmented capture, e.g. run#5
  i_slow 0.79s) · scorer **~5% and NOT actionable** (min proven best). **The Input Normalization Layer (INL)
  is THE fix; the matcher is not the lever.** U:high recapture would NOT help (faint queries would just fall
  to the next-nearest sink).

**4-run synthesis (accuracy 91.4 / 82.9 / 88.6 / 91.4; mean ~88.6%; FLAT high-variance — templates UNCHANGED since CMN-off, so swings = rendition variability, NOT progress):**
- **Culprit template SHIFTS every session** (U-spread #2, I:loud x3 #3, U:high/O:slow #4). **I:loud did NOT recur in #4 (0 wrongs)** -> per the >=2-session trigger it does NOT qualify -> re-capturing it would have been premature. The refined trigger correctly held us back.
- **Recurring = the STYLE, not the template:** degraded **low-pitch / slow / quiet** renditions drift to **back vowels (U, O)**. `I:low->U` recurred (runs #2 and #4). SLOW has a miss in every run.
- **Suspected ROOT INPUTS (not algorithm):** (1) **mic AGC/compression** — A:quiet(0.168)>A:normal(0.155), E:quiet(0.217)>E:normal(0.173) is physically impossible without dynamic-range compression -> Windows Audio Enhancements likely flattening volume labels; (2) **low-pitch/slow come out low-energy** (I:low this run 0.0231) -> low SNR -> back-vowel drift. Wrongs are at 22-25 (confidently wrong, NOT reject-garbage).
- **Phonetics:** I->U asymmetric (I->U x2, U->I x0) — degraded front-vowel I smears backward to U; U (already back) never drifts to front I.
- **NEXT instrumentation (highest value, awaiting go):** log **F0 (Hz)** + **duration (s)** per capture to VERIFY the pitch/speed labels (currently unverified — "low/high" is just a label). FIRST (free): user disables Windows mic AGC/Audio-Enhancements and re-runs.

**3-run synthesis (mean ~87.6%, high variance):** winner-template instrumentation (S2.2) DIRECTLY proved the failure mechanism — **a single poisoned template `I:loud` caught 3 wrong answers in run #3** (A:high, A:loud, E:loud — all loud/high renditions, pulled in via `min`-scoring, recognition.py:50). The CULPRIT SHIFTS by session (U templates dominated run #2; I:loud run #3) because the user doesn't repeat each style identically — but the ROOT is constant: **a few store-quality-flagged outlier templates (`I:loud` 23.9/0.9, `U:high` 32.2/0.1) catch off-target renditions.** Evidence chain on I:loud now complete: training-flag -> DB-outlier -> live wrong-wins. **Store-quality gate now HAS provenance** (good templates store at ~10-17; the 2 culprits at 23.9 & 32.2 -> a ~20 gate separates them). FIX options (await user): (1) re-capture I & U to replace the outliers; (2) store-quality gate at enroll. Recurring secondary: A:quiet too-quiet capture (runs #1,#2), E:slow (all 3 runs, ->A/->U/->reject).

**Cross-run read (2 of 3-5):**
- **High variance: 91.4% -> 82.9% (~8 pts).** Median margin actually ROSE (5.9->6.6), so corrects stayed healthy — the drop is from MORE outright wrong-letter landings, i.e. **session/voice drift**, not shrinking confidence. One run (91.4) was optimistic.
- **Attractor SHIFTS between sessions:** run#1 mild A-attractor (E:slow->A); run#2 strong **U-attractor** (A:slow, E:low, E:slow, I:low all -> U). The moving attractor = drift signature, not a fixed pipeline fault.
- **RECURRING (both runs, high confidence):** (1) `A:quiet` -> reject (39.6 then 53.4) = consistent **too-quiet-capture** problem (loose 0.012 peak gate lets faint quiet-A through; recognition then rejects). (2) `E:slow` wrong both runs (->A then ->U) = consistent **slow-style** weakness. SLOW + quiet-capture are the real, repeatable targets.
- **STABLE-strong:** O (6/7 then 7/7), U (7/7 both) as a *letter* — though U's templates are now over-attracting others (watch the U:high outlier).
- Need >=3 more runs before acting; don't overfit to either single run.

## Q1/Q3 deep analysis (2026-06-29, offline, read-only) — style labels & scoring
- **Q1 (inter-style distances) — style labels are NOT 7 acoustic clusters; the real axis is ENERGY.** Nearest-sibling within a letter groups by HI-energy {loud,high,fast} vs LO-energy {low,quiet,slow}: O & U show a CLEAN 2-group split (loud<->fast<->high; low<->quiet<->slow); A/I partial; E collapses to E:normal. So "low pitch"/"quiet"/"slow" are acoustically the SAME neighborhood -> winners cross-match (A:low->A:quiet, U:low->U:quiet). Model learned ENERGY, not the human labels. **U:high confirmed outlier (34.9 to nearest U sibling — outside the U manifold).**
- **Q3 (min vs avg-best-3, leave-one-out on templates) — scoring architecture is a MINOR factor.** MIN 33/35 (wrong o:high->u, u:high->o); AVG-best-3 34/35 (wrong u:high->a). Marginal gain; **U:high fails under BOTH** -> the outlier dominates regardless of min/avg. Downgrades the "min-score flaw" hypothesis to secondary. (Proxy: LOO on templates, not the real failing queries.)
- **Q2/Q4/Q5 CANNOT be answered retroactively** — they need the FAILING QUERY's features (which bins collapsed / where corruption begins / front-end-vs-DTW). Query is not stored (Rule 30: no raw audio). **Q5 is decisive** (front-end collapse vs matcher flaw). NEXT debug instrument (our pipeline, Rule-30-safe = features not audio): on each WRONG trial, dump the query MFCC to a debug file, compare to I-templates vs U-templates -> answers front-end vs matcher.
- **Revised confidence:** style-mismatch CONFIRMED; U:high outlier CONFIRMED; front-end spectral collapse PLAUSIBLE-but-UNPROVEN (needs Q5); min-score flaw DOWNGRADED.

## Agreed next steps (evidence-only; NO algorithm change yet)
1. **Clear M first** — cheap, zero-algorithm, removes proven contamination. Highest signal-to-effort.
2. **CMN ON vs OFF experiment** — the highest-value open question: is CMN erasing useful loudness/
   envelope info that could separate vowels (esp. E vs A)? Test with Q3 rigor before any DSP change.
3. **Do NOT** add onset/spectral weighting or a new distance metric yet — evidence insufficient.
   Isolate M + CMN effects first, then decide.
