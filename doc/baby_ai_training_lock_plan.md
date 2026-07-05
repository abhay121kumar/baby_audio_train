# Baby AI — Per-letter Training & Lock Plan (APPROVED design + build roadmap)

> Approved with the user 2026-06-28. Saved on E: per Rule 1. No code written yet (awaiting go).
> This is a NEW consumer of the shared producer (core/domain/recognition) — same recognition math,
> a guided training/lock harness on top.

## Approved style set (3 dimensions, clear words — NOT "soft")
Each letter is tested **7 ways**:
- **pitch:** normal / low / high
- **volume:** quiet / loud   (volume = loudness; "quiet" = low volume. The word "soft" is banned — confusing.)
- **speed:** fast / slow

## Console/log format — SUPERSEDED. The ONE canonical format is the BENCHMARK format.
> ⚠️ This early draft ("no typing", "no type what you said") was NEVER shipped and CONTRADICTS the
> shipped code. The one true on-screen format for ALL recognition capture/measurement is the
> **BENCHMARK format** in [baby_ai_live_voice_test_format.md](baby_ai_live_voice_test_format.md)
> (produced by `train_letters.py --benchmark` / `run_benchmark.ps1`). It DOES ask `> What did you
> actually say? type it:` (blind, before revealing the result) and DOES render `-> heard X via X:role`
> + confusion matrix. Do not implement the historical draft below — it is kept only as a record.

Historical draft (DO NOT USE):
```
  A - test 4/7   ·   say it:  QUIET   (low volume)
    Nexa heard  A            A 17.1 | O 19.0 | M 25.3    <- superseded by the BENCHMARK format
```

## Lock protocol (per letter)
- 7 tests/letter (one per style).
- **LOCK when: >= 6/7 correct AND every style correct >= once.**
- **Storage = strict 1-template-per-style (anti-poisoning, user directive).** Each letter has EXACTLY 7
  template slots keyed by style (NORMAL/LOW/HIGH/QUIET/LOUD/FAST/SLOW; reuse the existing `role` column).
  Testing/retrying a style OVERWRITES that style's slot — never appends. So 4 bad QUIET retries cannot evict
  the good NORMAL/LOUD/etc. A locked letter always has exactly 7 balanced templates.
- Wrong style -> overwrite that style's template + re-test only that style.
- On lock -> freeze that letter's 7 templates -> next letter.
- Order: vowels first (a,e,i,o,u), then consonants. Confusable families only get Phase 4 (CONDITIONAL).

## CHOSEN PATH: B — harness-first, DSP conditional (2026-06-28, measurement-driven)
Empirical check on the matcher proved peak-norm ALREADY handles loudness (distance 0.00 for a louder
copy); the quiet failure was int16 quantization (7.42) + noise (23.76) + quiet-query-vs-LOUD-template
mismatch. So **per-style templates (quiet-vs-quiet) are the real fix** — NOT a matcher change. Therefore:
- NO matcher change, NO feature_version bump, NO template wipe (Path A) unless proven needed.
- Build the harness with per-style templates first; add the noise gate/CMVN ONLY if quiet still fails
  after per-style training (conditional, like the Phase-4 group rule).
- `_FEATURE_VERSION` stays 2 -> new vowel templates coexist with existing v2; no crash, no wipe.

## Build roadmap (REVISED 2026-06-28 per user — LINEAR: fix math -> harness -> mass train)
Starting set: **vowels a, e, i, o, u** (one coherent phonetic family), then expand to consonants.
Each phase: ONE focused change, Rule 6 full-suite + exercise changed path, Rule 8 live-test before production.

1. **Phase 1 — FIX THE MATH / DSP FIRST (foundation).** In the matcher (one place):
   - **Drop C0** (0th cepstral coeff = log-energy) -> loudness-invariant features (directly kills the
     volume/SNR "zoom" bug). Delta coeffs already capture consonant onsets.
   - **CMVN** (add variance norm to existing CMN); **noise gate** (zero sub-threshold frames -> SNR);
     optional **more mel bands**; consider RMS-over-speech-frames norm instead of peak.
   - **Bump _FEATURE_VERSION** -> old templates invalid.
   - **Storage policy:** 1-template-per-style upsert (exactly 7/letter, overwrite by style; reuse `role` col).
   - Re-enroll the 5 vowels across the 7 styles with the new features + storage.
   - **VERIFY a QUIET vowel recognizes correctly** (the known bug case) BEFORE moving on.
2. **Phase 2 — Build the training/lock HARNESS on the stable foundation.** `scripts/train_letters.py`
   (+ `run_train.ps1`, log `train-<ts>.log`): 7-style dictated loop, auto-judge, passed X/7, lock >=6/7 +
   every-style, store-on-fail via the 1-per-style overwrite. Consumer of the shared producer (no new math).
3. **Phase 3 — Mass train a,e,i,o,u, LOCK each;** then expand to consonants.
4. **Phase 4 — Per-group discrimination = CONDITIONAL FALLBACK ONLY.** Do NOT build unless Phase 3 PROVES the
   upgraded math still cannot separate a confusable family (e.g. ee-family B/C/D/E/G/P/T/V). Keep the pipeline
   uniform by default; do not add per-family weights pre-emptively.

Rationale: Phase 1 changes the feature math (invalidates templates), so it must come first; the harness and
all training are then built once, on locked DSP. Avoids debugging harness logic against DSP false-negatives.
