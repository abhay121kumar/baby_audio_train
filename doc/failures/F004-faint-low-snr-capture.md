# F004 — Faint / low-SNR capture (no SNR to recover)
**Status:** OPEN
**First seen:** run #1   **Last seen:** re-enroll train-20260630

## Symptom
Some captures arrive near-dead (gained peak 0.01–0.05) even when the user intends normal/loud volume.
Sometimes a "loud" rendition is quieter than a "quiet" one (dynamic-range compression / AGC). A faint
template then gets stored and behaves as a weak/unreliable anchor.

## Evidence (proof)
- re-enroll: `E:slow peak 0.014`, `O:low 0.044`, `O:slow 0.121`, `U:normal 0.154`; `U:slow` first attempt
  0.0081 (correctly rejected by the silence floor), recaptured at 0.459.
- run #6: `O:loud` peak 0.085 — "loud" label but faint capture.
- prior runs: A:quiet (0.168) > A:normal (0.155), E:quiet (0.217) > E:normal (0.173) — physically impossible
  without compression.

## Root cause
Mic + Windows audio pipeline deliver inconsistent levels; once a capture is low-SNR, the information is
not in the signal — no downstream DSP can recreate it. Distinct from F001/F002 (those were segmentation
destroying a *present* signal; this is the signal genuinely being weak).

## Fix / Decision
- Per Rule 10 we do NOT ask the user to change mic/Windows/volume. Must absorb in software.
- 2B retains the faint body (helps), but cannot manufacture SNR. 2A adaptive gain (deferred) will boost
  faint input *before* feature extraction and prevent loud-input clipping; still bounded by true mic SNR.

## Lesson (so we don't repeat it)
A faint-capture failure is NOT a recognition bug to fix in the matcher. Separate "signal was destroyed"
(F001/F002, fixable) from "signal was never strong" (F004, capture-layer / continual-learning territory).

## Recurrence watch (check every run)
Log peak per capture. Flag any STORED template with **peak < 0.05** — it is a likely weak anchor; if it
later shows up as a wrong-winner (F003 tally), prioritise recapturing that slot.

## History
- 2026-06-30 re-enroll: E:slow stored at peak 0.014 (a near-dead template now in the DB); U:slow first try rejected (0.0081).
- 2026-06-30 run #7: **5 of 9 wrongs were faint captures** — E:quiet peak 0.046, E:fast 0.049, U:low 0.043,
  A:quiet 0.16, U:quiet 0.20 (all FRONT-END collapse). This is now the DOMINANT wrong category.
- 2026-06-30 run #8 (88.6%): **ALL 4 wrongs faint** — E:high peak 0.034, U:normal 0.020/0.16s, U:low 0.023,
  U:quiet 0.014/0.14s (all FRONT-END). F004 is THE consistent through-line across #6/#7/#8.
- **CORRECTION (2026-06-30): 2A adaptive gain is NOT a clean fix for F004.** `extract_features` already
  peak-normalizes ([acoustic/__init__.py:43-45]), so amplifying a faint capture can't add acoustic SNR —
  the noise is amplified equally. 2A helps only (a) loud-input clipping and (b) int16 quantization
  (`feats()` does `(seg*32768).astype(int16)`; a peak-0.015 clip uses ~500/32768 levels). Acoustic SNR is
  unrecoverable post-capture. Realistic levers: **continual learning** (enroll the user's faint renditions
  so faint queries match faint templates — the designed digital-child mechanism) and/or low-SNR
  reject-and-reprompt. To be decided with the user.
- **2026-07-01 ROADMAP-DECIDING MEASUREMENT — residual failure distribution of the LOCKED (post-C0, 24-dim) V1
  pipeline.** Bucketed all residuals: golden deterministic (5) + live #10 (2); live #9 had 0. **FAINT/low-SNR
  = 5/7 (~71%)**, 3 CONFIRMED by peak (`r8_u_quiet` 0.0143, `r8_u_normal` 0.0200 [mis-tiered T1 by style!],
  live `U:slow` 0.0441) + 2 likely (`r7_u_low`, `r6_a_low`, low-style, no per-clip peak logged). **CLEAN-audio
  A<->E structural overlap = 2/7 (~29%)**, 1 confirmed clean (live `A:slow` peak 0.7768, FRONT-END, heard E).
  Geometry: U-drain (U->A/O) 4/7, A<->E 2/7, A->O 1/7; every peak-confirmed faint failure = FRONT-END verdict
  (features collapse before the matcher). **=> F004 is the DOMINANT residual bottleneck on the locked pipeline,
  confirming the pre-C0 #6/#7/#8 pattern carries through.** DECISION INPUT: fix faint-capture FIRST (before
  continual learning), because continual learning fires right after a miss = mostly faint moments, so enabling
  it first would ingest degraded "corrected" templates. **The 1b fix is low-SNR DETECT -> gentle reject-reprompt
  (Rule 10, "say that again?" never "speak louder"), NOT adaptive gain (already shown above it can't add SNR).**
  CAVEAT: N=7, 2 of 5 faint inferred from style not peak -> a properly-powered % needs per-clip peak logged for
  ALL benchmark trials (1-line add to `all-queries.log`, currently logs distance) + 1-2 live runs.
- **REFINEMENT (user, 2026-07-01) — "adaptive gain is dead" is TOO BROAD; scope it precisely.**
  - **POST-capture normalization = dead.** `extract_features` already peak-normalizes + int16-quantizes, so
    amplifying AFTER the noise floor is baked in adds no acoustic SNR.
  - **PRE-capture gain / hardware-or-driver AGC / capture-threshold tuning = UNTESTED, may help.** These act
    BEFORE quantization and before the noise floor dominates -> a legitimate 1b avenue, not yet tried.
  - **Mechanism precision (verified vs source, not assumed): CMN is OFF in the vowel pipeline** (`use_cmn=False`),
    so "CMN amplifies noise" does NOT apply here. The active faint-capture culprits are **peak-normalization**
    (scales a noise-dominated clip to full range) + **int16 quantization** (peak-0.02 clip uses ~650/32768 levels).
  - **1b levers in order:** (1) low-SNR detect -> gentle reject-reprompt [primary, Rule 10 "say that again?"];
    (2) pre-capture gain / AGC / capture-threshold [untested, may help]; NOT post-capture gain [dead].
- **2026-07-01 RUN #11 (benchmark-225648, LOCKED pipeline, peak-instrumented) — COUNTER-EVIDENCE to "faint dominates".**
  33/35=94.3%. Peak dist min0.0142/p25.196/med.328/p75.489/max1.0; only 2/35 faint (<0.05). **BOTH wrongs =
  MATCHER verdict, NOT front-end faint-collapse:** A:slow->E peak **0.1263 (NOT faint)**, U:slow->O peak 0.0269
  (faint). **The single faintest clip (e:loud 0.0142) was CORRECT; 4 of the 5 lowest-peak clips correct.** =>
  in THIS run faintness did NOT drive failures (contrast #6/#7/#8 which were front-end faint-collapse on the OLD
  26-dim pipeline). Recurring LOCKED-pipeline pattern across #10+#11 = the **SLOW style**: A:slow->E (NOT faint,
  A<->E structural overlap) + U:slow->O (faint, U-drain). **A faint reject-reprompt gate would help only the
  U:slow half, and here would re-prompt ~4-5 CORRECT captures (peak 0.014-0.067) to catch 1 wrong = bad trade.**
  DECISION: do NOT build the 1b gate on this evidence; the "71% faint" was an OLD-pipeline aggregate. Need 2-3
  more peak-instrumented runs to build the peak<->correctness distribution before any threshold (F008: 1 run,
  2 wrongs, underpowered — but a genuine counter-example). The instrumentation now makes this accumulation cheap.
- **2026-07-01 RUN #11 deep-trace (advisor DTW-length theory REFUTED by code + data; "rogue template" downgraded).**
  Full stage4 tables verified. **(a) DTW-length-bias theory FALSE:** `MfccDtwMatcher._dtw` returns
  `d[n,m] / (n+m)` ([infrastructure/acoustic/__init__.py:144]) = LENGTH-NORMALIZED, so "longer query racks up
  higher distance / short template wins by short path" is divided out. Data agrees: wrong #1 winner is **E:slow
  (a SLOW/long template), not short.** **(b) "rogue/overfit E:slow" OVERSTATED:** steal margin only 0.2
  (E:slow 16.2 vs A:low 16.4); exposure E:slow correct=2 wrong=1 -> coin-flip, not a pathological outlier.
  **(c) REAL signal = slow-style SELF-mismatch:** the slow query barely matches its OWN slow template
  (A:slow->A:slow tmpl 22.2 while A:low 16.4; U:slow->U:slow tmpl 24.3 while U:fast 17.9) -> high intra-class
  variance on the SLOW style + adjacent classes (A<->E, U<->O). **(d) These are Case-B thin-margin overlap
  steals — the L4 boundary analysis already ruled template surgery out (drain moves); deleting E:slow would
  repeat F007.** => residual ~5% = FEATURE-SPACE OVERLAP on adjacent vowels, worst on the high-variance slow
  style = near the whole-clip MFCC+DTW ceiling; NOT a faint bug, NOT a rogue-template bug. Bottleneck re-rank:
  faint med-low · slow-style self-mismatch HIGH · rogue-template LOW · A<->E/U<->O overlap HIGH.
- **1b STEP 1 DONE (2026-07-01): per-clip capture-peak now instrumented.** `train_letters` benchmark records raw
  peak per trial -> `all-queries.log` 6th column + a report line "capture-peak distribution" + a PROVISIONAL
  "faint captures (peak < 0.05)" count (`FAINT_PEAK_WATCH=0.05`, report-only, NOT gated). This automates the
  recurrence-watch below and gives the PHYSICAL distribution to DERIVE the real reject-reprompt threshold
  (step 2). Also fixes the style-vs-physical confound (r8_u_normal is "normal" style but peak 0.020). 237 tests
  pass (+3: peak distribution, backward-compat no-peak, 6th-column log). Recognition path UNTOUCHED (harness only).
