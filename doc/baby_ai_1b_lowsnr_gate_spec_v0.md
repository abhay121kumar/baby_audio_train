# 1b — Low-SNR reject-reprompt gate — ISOLATED SPEC v0 (front-end only; design in parallel)

> Status: DESIGN. Step 1 (peak instrumentation) is DONE and in `train_letters`. Steps 2-4 pending a live
> capture-peak distribution. This gate is a CAPTURE-LAYER guard: it NEVER touches `core/domain/recognition.py`,
> the matcher, the locked v3 templates, or the DB (Rule 11 production isolation). No threads/DB in the capture
> path -> cross-thread sensitivity N/A (same as the 2B/2C segmentation work).

## 1. Why (evidence)
Residual-failure measurement of the LOCKED pipeline (F004, 2026-07-01): FAINT/low-SNR = ~71% of residuals
(3/7 confirmed by peak: 0.0143, 0.0200, 0.0441; clean failures sit at peak 0.77). Faint captures collapse in
the front-end (FRONT-END verdict) BEFORE the matcher runs, so no scorer/template change can fix them. And
continual learning (1a) fires right after a miss = mostly faint moments -> enabling 1a first would ingest
degraded templates. So: gate the faint captures FIRST.

## 2. What it does (behaviour)
On each capture, BEFORE recognition/storage:
- Compute a level/SNR signal from the segment (peak is logged today; may add an rms-based SNR proxy, see §4).
- If below the faint threshold -> DO NOT recognize, DO NOT store. Emit a gentle, Rule-10 reprompt
  ("I didn't quite catch that - say it again?"), and re-capture.
- Bounded retries (e.g. 2-3). If still faint, degrade gracefully (accept-best-effort or skip the item) -
  NEVER loop forever, NEVER blame the user / mic / environment (Rule 10).
- A clean capture passes straight through unchanged -> zero effect on the locked recognizer's behaviour.

## 3. Where it lives (isolation)
- In the shared capture helper (`enroll_letters._record`/`_analyze`) or a thin wrapper the consumers call
  AROUND capture. It is upstream of `feats()`/`recognize()`. The producer + locked recognizer are untouched.
- The existing `_analyze` silence-floor (`peak < max(ABS_FLOOR, REL_K*peak)`) already REJECTS near-dead clips;
  this gate extends that idea from "silence" to "too faint to trust" with a reprompt instead of a hard fail.

## 4. Open questions -> DECIDE from the step-2 distribution (do NOT hardcode now)
- **Threshold value:** derive from the logged capture-peak distribution across 1-2 live benchmarks. Place it
  safely BELOW the clean-capture cluster (so false-reject of good captures ~= 0) and ABOVE the faint-failure
  cluster (~0.014-0.044). Provisional watch flag today = 0.05 (`FAINT_PEAK_WATCH`), report-only, NOT the gate.
- **Signal: peak alone vs an SNR proxy?** Peak is coarse. A noise-floor-relative measure (voiced-segment rms
  vs pre-roll-silence rms) may separate faint-fail from clean better. The debug dumps already compute rms +
  zcr; step 2 checks whether peak alone cleanly separates the two clusters or an rms/SNR proxy is needed.
- **Retry budget + graceful-degrade behaviour** (how many reprompts, then what).

## 5. Validation plan (how we'll know it works)
- **NOT the golden set** — golden clips are post-segmentation features with no raw audio/peak (Rule 30), so
  they bypass capture entirely; the gate is upstream of features. Golden MUST stay 100/105 (the gate can't
  change it) — that itself is a regression check (the gate didn't leak into recognition).
- **Unit tests** (fake captures): faint -> reprompt (not recognized/stored), clean -> passes through, retry
  budget respected, graceful degrade, never infinite loop.
- **Live benchmark** (`run_benchmark.ps1 --dump-all`): does re-prompting the faint captures raise first-pass
  accuracy toward the clean-capture ceiling, with false-reject of good captures ~= 0?

## 6. 7-point
| # | | |
|---|---|---|
| 1 | log proof | F004 residual dist ~71% faint (peaks 0.0143/0.0200/0.0441 vs clean 0.77); FRONT-END verdicts |
| 2 | layer | capture / front-end (upstream of features + matcher) |
| 3 | confidence | HIGH that faint is the dominant bucket; MEDIUM on exact threshold (needs step-2 data) |
| 4 | assumptions | faint captures are intermittent (retry usually lands clean — #9 hit 35/35); a level/SNR signal separates faint-fail from clean |
| 5 | regression risk | ~zero to the locked recognizer (gate is upstream, clean captures unaffected; golden must stay 100/105) |
| 6 | dependency | step-2 live capture-peak distribution to set the threshold + choose peak-vs-SNR signal |
| 7 | tradeoff | a reprompt costs one extra utterance on faint captures vs silently mis-recognizing / poisoning memory |

## 7. Sequence (locked with user, 2026-07-01)
1. Instrument peak logging - **DONE**.
2. Define faint threshold from the benchmark capture-peak distribution (needs 1-2 live runs).
3. Add the low-SNR reject-reprompt gate (this spec).
4. Re-run golden (must stay 100/105) + live benchmark (accuracy up, false-reject ~0).
5. ONLY after 1b stabilizes -> start 1a continual learning (on now-clean captures, golden-gated).
