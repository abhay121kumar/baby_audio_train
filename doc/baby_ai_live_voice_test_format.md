# Baby AI — LIVE Voice Test Format (canonical) + testing preference

> Saved on E: per Rule 1 (the Claude memory dir is on C: and is forbidden; project memory = CLAUDE.md + doc/).
> Date: 2026-06-26.

## USER PREFERENCE (must honor)
- **The user wants the LIVE VOICE TEST as the proof that voice/recognition features work — NOT automated/offline tests.**
- Automated unit tests still run for code correctness (Rule 6), but they DO NOT count as proof a voice feature works. Only the user speaking into the mic and seeing the guided result counts.
- The live test must be **guided, step-by-step**, in the EXACT format below ("this exact format i wanted"). Do not change the on-screen format without being asked.
- When a recognition fails: do NOT stop — keep going, then read `logs/recognize-<ts>.log` and debug from the real distances.

## The two scripts (E:), launched visibly via Start-Process
- **Enrollment:** `scripts/enroll_letters.py` (+ `scripts/run_enroll.ps1`) — capture 5 templates per letter, MFCC+DTW, stored in `baby_state.db`.
- **Live recognition test:** `scripts/recognize_letters.py` (+ `scripts/run_recognize.ps1`) — the format below. Reuses enrollment's `_record/_analyze/_Tee/SR/RECORD_SECONDS` so capture + log are byte-identical (preprocessing parity). Standalone (no session threads -> no cross-thread DB crash).

## Canonical LIVE recognition format (current behavior)
```
=========================================
 Nexa letter recognition
 Enrolled: A M O
 Follow the prompts. Speak ONLY the letter, clearly and consistently.
=========================================

=== Recognizing letter A  (attempt 1/3) ===
Speak:  A
> Press Enter when ready, then say "A" clearly...
Recording... speak now!
   level [####                ] 0.0400          <- live meter while you speak
Captured.  Quality: GOOD  (raw peak 0.1981, gained 0.9903, 0.43s).
  Nexa heard: A
  Top matches:
    A -> distance 11.5
    O -> distance 14.2
    M -> distance 21.1
> What did you actually say? type it: a          <- you type what you really said
RESULT: MATCH
> Press Enter for next attempt...

...after 3 attempts...
Letter A: 2/3 matched   (heard: A, M, A)
> Press Enter for next letter...

...after all letters...
=========================================
Recognition test done.  Matched: 7/9
  A: 2/3   (heard: A, M, A)
  M: 2/3   (heard: M, A, M)
  O: 3/3   (heard: O, O, O)
=========================================
```

### Format rules baked in (do not silently change)
- **3 attempts per letter** (`ATTEMPTS_PER_LETTER=3`) — catches pronunciation/slang variation.
- The 6-step compare loop: prompt `Speak: X` -> record (live meter) -> `Nexa heard: X` + `Top matches` -> user types what they said -> `RESULT: MATCH/MISMATCH` -> repeat. Mismatch does NOT stop the test.
- **Typed-answer retry:** accidental blank Enter re-prompts up to 3 times ("nothing typed -- please type the letter you said. N tries left"); only 3 real blanks => `SKIPPED (not counted)`.
- **Too-quiet capture** (`peak < 0.012`) => `Rejected (does not count)` -> redo, does NOT burn an attempt.
- **Unrecognizable capture** (`best distance > REJECT_DISTANCE=35.0`) => `Nexa heard: (not sure -- ... too far to trust)` -> redo, does NOT guess, does NOT burn an attempt. (Catches clipped/garbled blips e.g. a 0.17s clip with distances 56-77.)
- **Close call** (top1 vs top2 margin `< CLOSE_MARGIN=1.5`) => flagged inline `(close call: X vs Y, margin Z)`.
- Per-letter tally is `matched / actually-answered` (skips excluded). Final summary lists each letter.

## Reference run (user-supplied, the format they confirmed)
- Enrolled A/M/O; result 7/9 — A: 2/3 (heard A,M,A), M: 2/3 (heard M,A,M), O: 3/3.
- A#2 was a 3-way tie (A/M/O all ~15.5, margin 0.0) -> live A drift.
- M#2 was a clipped 0.17s capture (distances 56-77) -> now REJECTED instead of guessing "A".

## Status of A/M/O recognition
- Working live. O solid (3/3). A & M ~2/3, limited by A/M/O acoustic closeness + fixed-snapshot templates (live A drifts from enrolled A).
- Recommended next (awaiting user go-ahead, writes to DB): continual learning — a correction (Nexa mishears, user types the right letter) adds that capture as a new bounded template (N=5) so accuracy climbs with use.
