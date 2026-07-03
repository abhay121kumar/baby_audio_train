# F013 — Out-of-vocabulary input confidently swallowed by the nearest vowel (closed-set limitation)
**Status:** OPEN (design gap, known + bounded; guards defined for v1 learning)
**First seen:** Loop v0.5 measurement session (loop-20260703-013203)

## Symptom
When the user speaks a letter that is NOT enrolled (closed set = a/e/i/o/u), the recognizer can
CONFIDENTLY classify it as a vowel instead of rejecting it.

## Evidence (log proof, loop-recognitions-20260703-013203 + loop-debug-20260703-013203)
- n=11: said **S** ("ess") -> heard **I, CONFIDENT**, dist 19.4, margin 2.5. Full table: `I 19.4 | A 22.0 |
  O 28.2 | U 28.6` (E > 28.6). 19.4 sails under reject=25 -> accepted confidently.
- n=10: said **W** -> heard O, **UNCERTAIN** (margin 0.6) — the GOOD case: OOV landed uncertain.
- Session-1 non-letter inputs (`DONE`, `FUCK YOU`) also produced accepted-but-uncertain vowels.

## Root cause
`reject=25` was calibrated to separate REAL VOWELS (<=22.8) from GARBAGE (>=27.5) — NOT to separate vowels
from OTHER SPOKEN LETTERS. Letter-names embed vowels (F010/F011: "ess" carries /E/-family energy), so an
OOV letter lands mid-range (~19-24) inside the accept region. The closed-set design has no OOV rejection
beyond that single distance threshold. This is a DESIGN LIMIT of V1, not a regression.

## Consequence / guards (BINDING for v1 continual learning)
1. **Never learn from a correction whose truth is NOT an enrolled token.** If the user corrects to "S",
   v1 must SKIP (log-only) — otherwise learning would create a letter-name template inside the vowel space
   = exactly the F010 cross-token poisoning, self-inflicted.
2. UX: Nexa confidently answering "I." when the user said "S" is a known behavior of the closed set;
   fixing it properly = V2 (OOV modeling / letter-name engine, F011). Do NOT tune reject=25 for this
   (it is frozen, Rule 13, and tuning it down would reject real faint vowels).

## Lesson
A distance threshold calibrated as vowel-vs-garbage is NOT an open-set rejector. Closed-set systems need
an explicit vocabulary guard at every learning/correction entry point.

## Recurrence watch
Loop sessions: any CONFIDENT turn whose typed truth is not in the enrolled set -> count here, never learn it.

## History
- 2026-07-03 loop v0.5: S->I CONFIDENT (19.4/2.5) = the proof case; W->O UNCERTAIN (good).
