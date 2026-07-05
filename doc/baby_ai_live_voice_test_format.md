# Baby AI — LIVE Voice Test Format (canonical) + testing preference

> Saved on E: per Rule 1 (the Claude memory dir is on C: and is forbidden; project memory = CLAUDE.md + doc/).
> Date: 2026-06-26; **CANONICAL FORMAT UPDATED 2026-07-03 -> the BENCHMARK format below is THE one.**

## ⭐ THE ONE CANONICAL MEASUREMENT FORMAT (user-confirmed 2026-07-03): BENCHMARK ⭐
**This is THE format for ALL recognition measurement/validation. Do NOT invent another. Do NOT use a
different one. Every "does it recognize X" test = this.** Produced by `train_letters.py --benchmark`
(launcher `scripts/run_benchmark.ps1`). For a NEW token set, target a staging/living DB with `--db PATH`.

> **WHY THIS KEEPS GETTING BROKEN — and the permanent fix (Rule 15):** every past format deviation came
> from *writing a NEW capture script and re-typing the display lines from memory* (v2_capture, letter_probe,
> autocap, the loop). Re-typing = re-wording = a new deviation, every time. **THE FIX: never write a new
> capture UI again.** THE ONE capture/measurement script is `train_letters` (`run_benchmark.ps1`). Any new
> need is a FLAG on it, never a new script/format:
> - subset of styles -> `--styles a,b,c`  · target another DB -> `--db PATH`  · dump MFCCs -> `--dump-all`
> - **save raw audio for V2 research -> `--save-raw DIR`** (renders the SAME benchmark screen; saves each
>   typed-confirmed raw window to an isolated dir). This replaced the deleted `v2_capture.py`.

```
=========================================
 Nexa BENCHMARK  (honest measurement -- NOTHING is written to the DB)
 Letters: R W Y
=========================================

----- BENCHMARK MODE  (fixed templates, no DB writes, no recognition retries) -----
 Enrolled: A E I O R U W Y

--- Letter R ---
  R - say it:  NORMAL pitch
  > Press Enter, then say "R"...
  Recording... speak now!
   level [####################] 0.3836  (peak)
  > What did you actually say? type it: r                     <- ASK FIRST (blind, no bias)
    NORMAL pitch             -> heard R via R:loud   (R 16.2 | Y 20.5 | O 21.1)   OK   <- reveal AFTER
  ... 7 styles/letter: normal, low, high, quiet, loud, fast, slow ...

=========================================
 BENCHMARK  first-pass accuracy = 15/21 = 71.4%
 margin distribution: min=0.3 p25=1.0 median=2.1 p75=3.5 max=4.6
 capture-peak distribution: min=0.0409 ... max=1.0
 faint captures (peak < 0.05, PROVISIONAL F004 watch, NOT gated): 1/21
 fragile corrects (report-only, NOT gated): margin<1=2  margin<2=6  distance>25=0
 confusion (row = prompted, col = heard):
              A     I     O     R     W     Y
       R      0     1     0     5     1     0
       ...
 template exposure (caused >=1 wrong; risk = false-rate x avg-wrong-margin; RANK ONLY): ...
=========================================
```
**Format rules baked in (NEVER silently change):** 7 styles/letter (normal/low/high/quiet/loud/fast/slow);
per-trial ORDER = prompt `X - say it: STYLE_HINT` -> record (live meter) -> **ask `> What did you actually
say? type it:` FIRST** -> then reveal `STYLE_HINT -> heard X via X:role  (top3 distances)  OK/WRONG`; typed
slip (typed != prompted) re-prompts (not counted), no recognition retries; final report = accuracy% + margin
dist + capture-peak dist + faint count + confusion matrix + template exposure. `--dump-all` also dumps every
query MFCC for offline golden re-score.

### TRAINING renders THE SAME benchmark per-trial format (user correction 2026-07-04 — FINAL)
- **`run_train.ps1 [--db PATH] <letters>` (writes templates) now literally REUSES `benchmark_trial`** —
  Phase 1 (capture+store) and Phase 2 (test-and-lock, >=6/7) both render the EXACT benchmark trial:
  prompt -> record -> **blind `> What did you actually say? type it:` FIRST** -> reveal
  `STYLE_HINT -> heard X via X:role  (top3)  OK/WRONG`; slip re-prompts, not counted/stored.
  Training's ONLY additions: the `stored X : style (peak, dur)` write-confirmation line + the Phase-2
  lock summary. **The old reveal-first "Nexa heard:/Top matches:/RESULT:" training screen is DELETED
  from the code** — there is no separate training format anymore.
- **AUTONOMOUS CHILD (the product loop, interactive):** `run_loop.ps1 [--learn]` — continuous listen ->
  speak -> type-to-verify -> gated learning. Different purpose (living interaction), not a benchmark.
- Everything else that just "checks recognition" MUST be the BENCHMARK format above. The old recognize
  (3-attempt) format below is SUPERSEDED for measurement; kept only as the frozen `recognize_letters.py`
  reference (do not edit; do not extend for new work — use benchmark).

---
## (Historical) recognize_letters 3-attempt format — SUPERSEDED for measurement by BENCHMARK above

## USER PREFERENCE (must honor)
- **The user wants the LIVE VOICE TEST as the proof that voice/recognition features work — NOT automated/offline tests.**
- Automated unit tests still run for code correctness (Rule 6), but they DO NOT count as proof a voice feature works. Only the user speaking into the mic and seeing the guided result counts.
- The live test must be **guided, step-by-step**, in the EXACT format below ("this exact format i wanted"). Do not change the on-screen format without being asked.
- When a recognition fails: do NOT stop — keep going, then read `logs/recognize-<ts>.log` and debug from the real distances.

## The two scripts (E:), launched visibly via Start-Process
- **Enrollment:** `scripts/enroll_letters.py` (+ `scripts/run_enroll.ps1`) — capture 5 templates per letter, MFCC+DTW, stored in `baby_state.db`.
- **Live recognition test:** `scripts/recognize_letters.py` (+ `scripts/run_recognize.ps1`) — the format below. Reuses enrollment's `_record/_analyze/_Tee/SR/RECORD_SECONDS` so capture + log are byte-identical (preprocessing parity). Standalone (no session threads -> no cross-thread DB crash).

### recognize_letters rendering (historical; SUPERSEDED for measurement by the BENCHMARK format above)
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
