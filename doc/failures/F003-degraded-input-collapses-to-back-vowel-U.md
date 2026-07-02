# F003 — Degraded input collapses to back vowels / the "U-drain"
**Status:** OPEN (the primary remaining recognition failure)
**First seen:** run #1   **Last seen:** re-enroll train-20260630 (Phase 2)

## Symptom
Degraded (faint / slow / low-pitch) renditions of A/E/I/O are recognized as **U** or **O** (back vowels).
The winning template is most often `U:high`. Asymmetric: front vowels smear toward U; U never smears to I.

## Evidence (proof)
- run #6: ALL three letter-errors → U — `A:low→U`, `O:loud→U`, `O:slow→U`, every one via `U:high`
  (U:high exposure 4 correct / 3 wrong, false-rate 43%).
- run #5: A:slow→U, I:low→U (both U:high).
- re-enroll Phase 2 (controlled, fresh templates): `U:quiet` heard A then O; `U:slow` heard E then A
  (failed → U locked 6/7); `A:loud` heard I (needed 3 tries).
- Wrong-trial dumps: most are FRONT-END (heard class closer on avg, whole table garbage on near-dead captures).

## Root cause
NOT a poisoned template (see F005 — min-scoring disproven; precision metric disproven F007) and NOT the
scorer (min kept). It is **front-end**: when features degrade, the query lands nearest the back-vowel/U
region of feature space. `U:high` sits in that sparse region, so it "wins the rubble." It is the DRAIN,
not the cause — removing it would just hand the drain to the next-nearest template.

## Fix / Decision
- Partly mitigated by 2B/2C (better capture shape → features degrade less often). Did NOT eliminate it
  (re-enroll still shows U confusions).
- Next levers (NOT yet done, in priority): 2A adaptive gain (anti-clip + faint boost, pre-feature);
  onset/feature weighting for slow vowels; continual-learning templates absorbing renditions.

## Lesson (so we don't repeat it)
Don't attack this by deleting "bad" templates or changing the scorer — both were tried and disproven.
Attack the front-end (why did the features degrade?) and confirm with the wrong-trial dump verdict.

## Recurrence watch (check every run)
Per benchmark: count errors landing on **U/O** and the winning template (the `wrong wins by template`
tally). Only recapture a specific slot if it crosses the trigger: wrong-wins ≥4 total AND ≥2 sessions
AND total exposure ≥8 AND false-rate ≥~20%.

## DRAIN IS EMERGENT — PROVEN (run #7, 2026-06-30)
After re-enroll the drain MOVED from `U:high` to `A:slow` (A:slow caught 3 wrongs, 0 correct). This is the
key test of the thesis. **Geometry proves A:slow is NOT a bad/outlier template:** its nearest neighbour is
its own sibling `A:quiet` (19.9); its nearest NON-A (`I:low`) is FARTHER (22.0); own-sibling mean 21.0. A
well-placed A template. It "won wrongs" only because degraded E/U queries collapsed into the A region and it
was the nearest A there (2 of its 3 wins are FRONT-END verdicts). => **Recapturing the drain is the U:high
mistake repeated** — the drain would just move to the next-nearest A template. Confirmed: drains are emergent
geometry artifacts, not poison. (E:low, U:low checked too — both nearest to their own class, not outliers.)

## BOUNDARY GEOMETRY — Case A vs Case B SETTLED (2026-06-30, scripts/analyze_boundary.py)
Cross-referencing the influence stealers with template geometry: **every stealer is Case B (crowded region),
none is Case A (bad/isolated template).** O:quiet gap +5.1, A:slow +2.1, E:low +6.6 (all: own siblings nearer
than any rival). The only ISOLATED templates (O:fast/O:slow, gap -1.6) cause ZERO errors (F007 reconfirmed:
isolation != harm). **=> template surgery cannot fix F003 — the drain just moves.** The real cause is
FEATURE-SPACE overlap: thinnest boundaries E<->U 19.6, A<->I 20.9, A<->E 21.4, O<->U 23.0. Future lever =
better vowel-separating features (Layer 2) + F004 capture quality, NOT templates/scorer (both exonerated).

## History
- 2026-06-29 run #5: A:slow→U, I:low→U.
- 2026-06-29 run #6: A:low→U, O:loud→U, O:slow→U (all U:high). U:high 4c/3w.
- 2026-06-30 re-enroll: U:quiet→A/O, U:slow→E/A (U 6/7), A:loud→I — confusion survives the segmentation fix.
- 2026-06-30 run #7: drain moved to A:slow (3 wrongs). A↔E boundary collapse (A→E ×2 via E:low, E→A ×2 via
  A:slow) + U→A ×2. Geometry: A:slow/E:low/U:low all nearest to own class -> NOT poison. Drain = emergent.
- 2026-06-30 run #8: drain moved AGAIN to O:quiet (3 wrongs, all U→O). **THREE runs, THREE different drains
  (U:high #6 → A:slow #7 → O:quiet #8).** No template recurs across sessions → the recapture trigger (≥2
  sessions) can NEVER fire by design. Definitive: the drain is an emergent geometry artifact, not a bad template.
- 2026-06-30 GOLDEN INFLUENCE (deterministic, `scripts/analyze_influence.py` over 105 frozen clips): top
  stealers = **O:quiet (4 wrong, 57% false-rate), A:slow (3, 50%), E:low (2)**. In nearly every wrong clip the
  truth is rank#2-3 with margin <2 → failures cluster on the A↔E and U↔O **boundaries**, on degraded queries.
  `--compare` vs OLD templates attributes the 9-fixed/6-regressed trade exactly: OLD's `U:high` CAUGHT faint U's
  (correct) but STOLE O's (r6_o_loud/r6_o_slow/r7_o_quiet); the new templates fixed those 3 O's but lost ~5 faint
  U's to O:quiet/A:slow. So it's a localized U/O boundary TRADE between specific templates — now quantified, not
  hand-waved. (Lever remains the boundary + F004 capture quality, NOT recapturing whichever template steals this week.)
