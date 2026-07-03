# F012 — Autonomous VAD capture violated the recognizer's preprocessing contract (train/serve skew)
**Status:** FIXED (Step-0 v2, 2026-07-03) — and it doubles as the Step-0 SUCCESS record.
**First seen:** Step-0 7-style run (autocap-20260703-000202)   **Fixed:** Step-0 v2 (autocap-20260703-002537)

## Symptom
The autonomous digital-child capture path (`MicPerceptionSource` energy-VAD segmentation) fed the LOCKED
vowel recognizer and scored **28/35 = 80%**, while the guided path (`_record`+`_analyze` 2B/2C trim) scored
**34/35 = 97.1%** on the SAME 35 captures.

## Evidence (paired, same audio — the decisive control)
- `logs/autocap-cmp-20260703-000202.log` (guided) = 34/35 ; `logs/debug-20260703-000202/all-queries.log`
  (VAD-raw) = 28/35.
- **6 of the 7 VAD failures were guided-OK / auto-WRONG (pure segmentation):** a_loud->E, o_high->O@27.8
  REJECTED(>25), u_fast->E, u_low->O, u_quiet->E, u_slow->E. (7th, i_slow->E, guided ALSO failed = genuine
  overlap, not segmentation.)
- **Distances (identical audio): guided 11-17 vs VAD-raw 17-28** (+6-11). Margin median 3.0 vs guided ~5-6.

## Root cause
The VAD clip = preroll(150ms) + speech + up to 350ms trailing silence, with **NO 2B/2C trim**. Those extra
silence frames force the global-endpoint DTW to align silence against the vowel-end template frame at high
local cost -> the length-normalized distance (`d[n,m]/(n+m)`) inflates (damped, not linear) -> margins
compress -> thin adjacent pairs flip (U->E/O) and borderline tokens cross the reject cliff (o_high 27.8>25).
**A classic TRAIN/SERVE PREPROCESSING SKEW:** the recognizer was validated on `_analyze`-trimmed clips; the
autonomous path served it raw VAD clips.

**Ruled OUT (verified, not assumed):**
- NOT CMN distortion — CMN is GATED OFF for vowels (`use_cmn=False`; [acoustic:96-97]); MFCC is frame-local,
  so appending silence does not corrupt vowel-frame features (refuted an advisor's "CMN Distortion Theorem").
- NOT the recognizer / templates / speaker / session — the guided control got 97.1% on the SAME audio.
- NOT faintness — guided `_analyze` handled the same faint captures (u_quiet 0.0243, o_normal 0.0045) at 97%.
- The trim is scale-invariant relative `max(0.006, 0.12*peak)` ([enroll_letters:94]), NOT a static 0.012
  (that's the post-trim reject); MAX_SPEECH_S caps over-long clips.

## Fix / Decision
Apply the guided `_analyze` 2B/2C trim to the VAD clip BEFORE recognition (reuse `_analyze` READ-ONLY;
frozen recognizer untouched; isolated in `scripts/autocap_probe.py`; format unchanged = 7-style benchmark).
**RESULT (Step-0 v2, autocap-20260703-002537): VAD+trim = 34/35 = 97.1% = the guided control.** Distances
back to 10.6-19.3 (mostly 11-14); margin median 6.3; nothing near reject 25 (max accepted 19.3). Only miss =
A:quiet->U (genuine A/U overlap, class means tied 21.0 = the recognizer's residual ceiling, not segmentation).
**GATE: GREEN.** **=> Step 0 passed WITHIN THE TESTED ENVELOPE** (same speaker, quiet room, isolated vowels,
cooperative turn-taking, 2B/2C trim preserved): the autonomous **CAPTURE PATH** is validated for the locked
recognizer. **This is NOT "the autonomous child is validated"** (a broader claim — needs the full loop + the
robustness dimensions in Known Limitations, all still unmeasured). Precise verdict: *autonomous capture path
transfers the locked recognizer, inside the current envelope, PROVIDED the trim stays in the live path.*

## ARCHITECTURAL REQUIREMENT (carry into the autonomous-child build)
The live capture MUST run the same `_analyze` 2B/2C trim on every VAD utterance before recognition. This is
the recognizer's preprocessing CONTRACT. (When building the real loop: `MicPerceptionSource`/`PerceptionEngine`
applies the trim; reuse `_analyze` read-only, do not edit the frozen recognizer.)

## Lesson (so we don't repeat it)
Train/serve preprocessing skew: reusing a validated model through a NEW capture path requires that path to
honor the EXACT preprocessing the templates were built with. Always verify with a paired same-audio control
(guided vs new) — it isolates preprocessing from model/speaker/session in one shot.

## KNOWN LIMITATIONS — the hidden environmental assumptions behind the clean 97% (do NOT overstate the number)
97.1% is a BEST-CASE, controlled-condition number, not a real-world robustness figure. It assumes:
- **Speaker-dependent** — templates enrolled by the SAME person testing (by design, RGS: one teacher).
- **Quiet room** — energy VAD (0.012) + **no CMN** => low noise robustness.
- **Isolated single tokens**, deliberate articulation, **cooperative turn-taking** (press-Enter-then-speak),
  **same mic + same session**, **closed 5-vowel set** (no true out-of-vocabulary rejection beyond distance).

**PREDICTED degradation (ALL UNMEASURED -> testable; do NOT state as fact — F006/F008 discipline):**
- **Different speaker:** likely SEVERE degradation (formant shift), but NOT proven "immediate collapse".
  Vowels are partly speaker-transferable (formant manifolds are structured: A open/front, U close/back), so
  it may be PARTIAL (rough guess: same-gender ~60-75%, cross-gender ~40-60%). Measure with a 2nd-speaker run.
- **Background noise (TV / 2nd talker / fan):** SERIOUS RISK, not guaranteed failure — depends on loudness,
  spectral overlap, close-mic, and vowel peak (energy VAD may false-trigger; no CMN to remove noise tilt).
  Measure with a controlled-noise run.
- **Different mic/channel, continuous/connected speech, far-field:** all expected to degrade; unmeasured.
Real-world robustness = OPEN + UNMEASURED. These are hypotheses with a testing plan, not established facts.

## Recurrence watch (check every autonomous run)
- Keep the 2B/2C trim in the capture path — removing it reintroduces the 80% collapse.
- Watch autonomous distances vs reject=25 (Mechanism-3, advisor): tuned on the guided distribution; this run
  landed comfortably <25 (max 19.3) so no recalibration needed YET, but re-check across sessions/speakers.
- Peak provenance: all-queries peak = full-window raw_peak; wrong-dumps peak = post-trim seg peak — they
  differ legitimately (different stages); align if it ever confuses a diagnosis.

## History
- 2026-07-03 Step-0 7-style (autocap-000202): VAD-raw 80% vs guided 97.1% -> skew identified (paired control).
- 2026-07-03 Step-0 v2 (autocap-002537): VAD+trim 97.1% = guided -> FIXED; GREEN; contract requirement recorded.
