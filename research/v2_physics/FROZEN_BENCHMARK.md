# FROZEN BENCHMARK v1 — the immutable evaluation (advisor-required, 2026-07-05)
> Anti-drift law: every future V2 method runs against EXACTLY this split + these metrics. The exp16↔exp17
> baseline mismatch (a pipeline artifact) is precisely why this is frozen. NEVER edit exp18/19/20/21 or
> this spec; new methods are NEW files that consume this benchmark READ-ONLY.

## The pinned evaluation (do not change)
- **Data:** `eval/v2_raw/{a,e,i,o,u,w,y}` — 7 letters × 7 styles per session.
- **Split (leakage-free, cross-session):** TRAIN = session `20260704-105511`; TEST = session `20260705-122553`.
- **Test size:** n = 49 clips (7 letters × 7 styles). Chance = 14.3%.
- **Preprocessing:** frozen `_analyze` 2B/2C trim (Rule 14); RAW formant frames (NO cubic smoothing —
  exp17's cubic over-smoothing was a confound, resolved in exp18).
- **Metrics (ALL of them, every method):**
  1. cross-session 1-NN accuracy
  2. paired bootstrap 95% CI of (method − baseline), 2000 resamples, seed 20260705
  3. McNemar exact p vs the comparison method
  4. per-clip / per-letter attribution (which clips flip; is a gain one-letter or general?)
  5. margin distribution WITHIN a representation (cross-rep margin comparison is INVALID — different DTW units)

## Frozen reference numbers (the bar to beat, n=49, this split)
| method | accuracy | notes |
|---|---|---|
| PLAIN formant-DTW | 69.4% | == exp16 (validates the pipeline) |
| MFCC-DTW (= shipped V1) | 77.6% | robust margins |
| BW-formant-DTW | 81.6% | highest point-acc; TIE with MFCC (McNemar p=0.77) |
| train-calibrated fusion | 85.7% | promising; +4 vs BW NOT significant (CI [-4,+12]) |
| ORACLE ceiling (>=1 of BW/MFCC correct) | 91.8% | fusion has ~10pt headroom; captures ~40% so far |

## Immutable experiment artifacts (never edit)
`exp18_clean.py` (controlled pipeline), `exp19_bootstrap.py` (significance), `exp20_complementarity.py`
(McNemar/Q/oracle), `exp21_calibrated_fusion.py` (train-calibrated fusion). Their logs
`logs/research-exp18..21-20260705.log` are the frozen record.

## FROZEN ASSUMPTIONS (advisor #7 — part of the benchmark definition; if any flips, it's Benchmark v2)
| assumption | status in v1 |
|---|---|
| single speaker | TRUE |
| same microphone / USB port / gain | TRUE |
| same room / ambient | TRUE |
| sample rate 16 kHz | TRUE |
| preprocessing = frozen `_analyze` 2B/2C trim | TRUE |
| LPC order = 16, formant band 90-4000Hz, bw<600 | TRUE |
| DTW = length-normalized, subsample ≤18 frames | TRUE |
| RAW formant frames (no cubic smoothing) | TRUE |
Any change to ANY row => a NEW `FROZEN_BENCHMARK_v2.md`; v1 is never edited or deleted.

## THE INSTRUMENT RULE (advisor #1/#2 — written law)
The benchmark is now a calibrated INSTRUMENT: methods are measured AGAINST it, not WITH it.
- **Algorithm changes CONSUME the benchmark.**
- **Benchmark changes NEVER consume algorithm results** (no tuning the eval to a method).
- Changing split / preprocessing / metrics / assumptions = Benchmark v2 (new file), never "v1.1".

## UNCERTAINTY SCOPE (advisor #3 — read before quoting any CI)
Every CI/p-value here is **LEVEL-1 (clip bootstrap within THIS one session pair)** — it quantifies
sampling noise over clips, NOT generalization over recording days/mics/fatigue/rooms. **LEVEL-2 (session
bootstrap across recording sessions) requires more sessions and is UNMEASURED.** Do not read Level-1 CIs
as "generalizes." The oracle 91.8% = **theoretical ceiling under a PERFECT selector**, NOT an achievable
number (some disagreements may carry no resolving information).

## How a NEW method plugs in
Write a NEW file that (a) builds its per-clip representation, (b) runs 1-NN DTW on THIS split, (c) reports
all 5 metrics above vs the relevant frozen reference. Do not modify the split, the sessions, or exp18-21.
When Speaker #2 exists, a SEPARATE frozen benchmark v2 (cross-speaker) is created; v1 stays untouched.
