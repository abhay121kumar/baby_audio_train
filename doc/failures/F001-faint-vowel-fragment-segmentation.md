# F001 — Faint vowel chopped to a fragment (fixed absolute threshold)
**Status:** FIXED (Step 2B, 2026-06-30)
**First seen:** run #5 (2026-06-29)   **Last seen:** run #6 (2026-06-29)

## Symptom
A faint/quiet/low-pitch vowel is mis-recognized or rejected. Although a fixed 1.8s window is recorded,
the trimmed segment handed to the matcher is a ~0.2s fragment (only the loudest core survives).

## Evidence (proof)
- run #5 `a_slow`: trimmed peak 0.035, **dur 0.21s** → all distances garbage → heard U.
- run #6 `A:low` peak 0.032 / **0.25s**, `O:slow` peak 0.026 / **0.22s**, `O:loud` peak 0.085 / 0.37s — all sank to U.
- Code: `_analyze` used `mask = np.abs(audio) > THRESHOLD` with `THRESHOLD = 0.012` on the 5×-gained signal
  (effective raw threshold 0.012/5 = 0.0024). A faint body sat below it → excluded → loud-core fragment.

## Root cause
Fixed **absolute** amplitude threshold for speech boundaries. Assumes a single mic/loudness operating
point — violates Rule 10 (Nexa must absorb any input level).

## Fix / Decision
2B relative threshold: `thr = max(ABS_FLOOR=0.006, REL_K=0.12*peak)` (scale-invariant + silence floor).
Regression: `tests/unit/test_segmentation.py::test_faint_vowel_is_not_chopped_to_a_fragment`,
`::test_relative_threshold_is_scale_invariant`.

## Lesson (so we don't repeat it)
Never gate speech on an absolute amplitude. Threshold relative to the clip's own peak. Mic / AGC /
distance vary; the front-end must be calibration-invariant.

## Recurrence watch (check every run)
Any captured slow/quiet/low vowel with **dur < 0.30s AND peak < 0.05** → suspect a re-introduced abs gate.
Re-enroll (train-20260630-002056) confirms fixed: slow durations now 0.28–0.46s (no 0.19–0.22s fragments).

## History
- 2026-06-29 run #5/#6: identified via 4-stage wrong-trial dump (verdict FRONT-END on near-dead captures).
- 2026-06-30: 2B shipped; re-enroll shows fragments gone (A:slow 0.42, I:slow 0.32, O:slow 0.28, U:slow 0.46).
  NOTE: durations are 0.22–0.74s — fragments eliminated, but NOT uniformly "0.4–0.8s" (an earlier over-claim).
