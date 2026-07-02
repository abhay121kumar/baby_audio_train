# F002 — Slow vowel chopped by the 150ms gap-break
**Status:** FIXED (Step 2C, 2026-06-30)
**First seen:** run #6 (2026-06-29)   **Last seen:** run #6 (2026-06-29)

## Symptom
A LOUD, clearly-voiced slow vowel is trimmed to a tiny segment (~0.19s) and then rejected — even though
the capture was strong. Loudness rules out F001 (faintness), so this is a distinct mechanism.

## Evidence (proof)
- run #6 `I:slow`: trimmed **peak 0.73 (loud!)**, **dur 0.19s**, all class distances ≈ 75 → rejected.
- Code: the `_analyze` walk broke at the first below-threshold gap longer than `GAP_S = 0.15s`, and there
  was **no minimum-retained-duration floor** — a 0.19s run passed straight through (> MIN_SPEECH_S 0.12).

## Root cause
A short (150ms) gap tolerance ends the speech run at any internal dip; nothing widens an implausibly
short result. Slow vowels with a quiet middle/tail get cut.

## Fix / Decision
2C: `GAP_S 0.15 → 0.30s` + anti-chop floor `MIN_RETAINED_S = 0.30` (if the trimmed run is shorter, widen
to the full voiced span: first-above … last-above). Regression:
`tests/unit/test_segmentation.py::test_slow_vowel_with_internal_dip_is_not_split`,
`::test_short_first_run_widens_to_full_voiced_span`.

## Lesson (so we don't repeat it)
Loudness ≠ correct segmentation. A strong signal can still be chopped by gap logic. Always sanity-check
the *retained duration*, not just whether speech was detected.

## Recurrence watch (check every run)
Any capture with **peak > 0.30 but dur < 0.25s** → suspect a gap-break regression. Re-enroll confirms
fixed: I:slow now 0.32s (was 0.19s).

## History
- 2026-06-29 run #6: I:slow loud-but-0.19s → rejected (75). Cleanest in-code proof of the chop.
- 2026-06-30: 2C shipped + regression-locked; re-enroll I:slow = 0.32s.
