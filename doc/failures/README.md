# Nexa failure records (living journal)

One file per **failure MODE** (a recurring pattern), NOT per individual wrong trial. When a mode recurs,
UPDATE its file (add a dated History bullet + bump "Last seen") — do not open a new one. On E: (Rule 1).

## The standing gate (operationalizes F006 + F008)
`eval/golden_v1/` + `scripts/eval_golden.py` = 105 FROZEN labeled feature-clips. Judge every
scorer/template/aggregation change by its **fixed vs REGRESSED** diff on this set BEFORE keeping it — never
by a single noisy live benchmark. (Limit: features only -> cannot test segmentation/front-end; those need
live runs. Rule 30.) This is the missing eval infrastructure; it is what makes continual learning safe (keep
a learned template only if it nets positive with no regressions).

## How to use (every benchmark/enroll run)
1. For each wrong trial, find the matching Fxxx and add a dated bullet under **History** (run #, symptom, numbers).
2. A genuinely new pattern → new Fxxx from the template below.
3. **Before proposing any fix, metric, or threshold — read this folder first.** Several "good ideas" are
   already recorded as disproven (F005 min-scoring, F007 gates). Don't re-litigate a closed one without NEW evidence.
4. Status: `OPEN` (active) · `FIXED` (code shipped + regression-locked) · `CLOSED` (disproven/decided) · `LESSON` (process).

## Index
| ID | Failure mode | Status |
|----|--------------|--------|
| [F001](F001-faint-vowel-fragment-segmentation.md) | Faint vowel chopped to a fragment (fixed absolute threshold) | FIXED (2B) |
| [F002](F002-slow-vowel-gapbreak-chop.md) | Slow vowel chopped by the 150ms gap-break | FIXED (2C) |
| [F003](F003-degraded-input-collapses-to-back-vowel-U.md) | Degraded input collapses to back vowels / U-drain | **OPEN** (primary) |
| [F004](F004-faint-low-snr-capture.md) | Faint / low-SNR capture (no SNR to recover) | **OPEN** |
| [F005](F005-minscore-poisoning-disproven.md) | "min-scoring poisons recognition" → switch to mean-3 | CLOSED (disproven, keep min) |
| [F006](F006-process-failure-only-sample-bias.md) | Concluding from failure-only samples (sample bias) | LESSON |
| [F007](F007-process-metric-without-provenance.md) | Thresholds/metrics without provenance (disproven gates) | LESSON |
| [F008](F008-process-single-run-causal-attribution.md) | Single-run causal attribution (need 2×2 + variance band) | LESSON |
| [F009](F009-human-articulation-instability-pure-phoneme.md) | Human articulation instability for pure-phoneme mode ("FM6") | OPEN |
| [F010](F010-multiprototype-nameform-crosstoken-interference.md) | Naive multi-prototype pool: vowel-bearing name-forms steal cross-token queries | OPEN (blocks POC) |
| [F011](F011-alphabet-consonant-nameform-engine-boundary.md) | Alphabet consonant / letter-name = boundary of whole-clip DTW on vowel-tuned features; V1 defers letter-names | CLOSED (V1 scope) |
| [F012](F012-autonomous-vad-preprocessing-contract-skew.md) | Autonomous VAD capture skipped the 2B/2C trim (train/serve skew) -> 80%; FIXED by trimming VAD clips -> 97.1% (Step-0 GREEN) | FIXED |
| [F013](F013-oov-input-confidently-swallowed.md) | Out-of-vocabulary letter ("S") confidently classified as a vowel (closed-set limit; reject=25 is vowel-vs-garbage, not open-set) | OPEN (v1 guard defined) |
| [F014](F014-golden-set-blindness-gate-measures-harm-not-usefulness.md) | Golden gate measures HARM not USEFULNESS (7 kept, golden-invisible — yet held-out live failures FIXED); hardset built | FIXED (hardset; cross-session validated) |
| [F015](F015-Y-I-shared-nucleus-body-dominates-onset.md) | Y("why") steals I("eye"): whole-clip DTW body (/aɪ/) outweighs /w/ onset; structural (V2), not tunable | OPEN (Y deferred to representation track) |
| [F016](F016-template-recency-bias-same-sitting-benchmark.md) | Same-sitting benchmark after training: fresh templates win contested ties (live I 1/7 vs golden 21/21 vs cross-session I 5-6/7, IDENTICAL pool) | OPEN (rule: train and measure in DIFFERENT sittings) |
| [F017](F017-gate-simulation-commit-skew-eviction-forgetting.md) | Learning gate simulated ADDITION but commit EVICTED -> proven faint-U learning silently destroyed (hardset 2/2->0/2); gate+commit skew + report-only hardset | FIXED (simulate_commit_pool + G6 hardset gate + DB ground-truth reload; +5 tests) |
| [F018](F018-onesided-hardset-gate-asymmetry.md) | One-sided hardset (manual promotion skipped a session) -> G6 protected Y's territory, blocked I's defenders; live I 4/4 -> 3/20 -> 7/35; main thief = ENROLLED Y:slow | FIXED (promote_failures auto at every sleep + backfill; hardset 66, both classes guarded) |

## Template (copy for a new Fxxx)
```
# Fxxx — <short title>
**Status:** OPEN | FIXED | CLOSED | LESSON
**First seen:** run #N (date)   **Last seen:** run #M (date)

## Symptom
What is observed (user-visible / log-visible).

## Evidence (proof — quote real numbers/log lines, never guess)
...

## Root cause
...

## Fix / Decision
... (+ regression test path if FIXED)

## Lesson (so we don't repeat it)
...

## Recurrence watch (check this every run)
...

## History
- YYYY-MM-DD run #N: ...
```
