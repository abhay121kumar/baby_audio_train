# F008 — Attributing a one-run accuracy change to a single cause (without the 2×2 / variance band)
**Status:** LESSON (process)
**Occurred:** 2026-06-30 (run #7 "regression → A:slow is poison")

## What happened
Run #7 scored 26/35 (74%) vs run #6's 31/35 (89%). The fast read was "2B/2C+re-enroll caused a regression;
A:slow is the new poison template; recapture A:slow/E:low/U:low." Two confounds were missed:
1. **The variance band.** Runs #1–6 swung 80%–91% on IDENTICAL templates — pure rendition variance of ~11
   points. One run at 74% cannot, by itself, establish a stable regression.
2. **Template effect vs session effect were entangled.** Both the templates (re-enrolled) AND the spoken
   queries (a new session) changed at once, so a single number can't say which moved.

## The decomposition that settles it (do this every time templates change)
Re-score BOTH query sets against BOTH template sets (we keep the old DB as a backup + dump all queries):
```
                 run#6 queries   run#7 queries
  OLD templates    31/35 (89%)     29/35 (83%)
  NEW templates    30/35 (86%)     26/35 (74%)
```
- **Same column = template effect** (same spoken queries): new templates cost only 1 (run#6 q) to 3 (run#7 q).
- **Same row = session effect** (same templates): run#7's queries are 2–4 harder than run#6's.
- Plus **leave-one-out separability: NEW 94% = OLD 94%** (the template SET is as clean as before — NOT contaminated).
- Plus **geometry: A:slow/E:low/U:low each nearest to their OWN class** — not outliers (see F003).

Conclusion: the drop was ~half a small new-template effect, ~half a harder session (faint queries, F004) —
COMPOUNDED. NOT template contamination, NOT a poison template.

## Lesson (so we don't repeat it)
- Never attribute a one-run accuracy change to a single cause. Decompose with the 2×2 (template × query) and
  compare against the known variance band first.
- "The drain moved to template X" is expected and emergent (F003); it is NOT evidence that X is bad. Check
  geometry (is X nearest to its own class?) before proposing a recapture.
- Respect the recapture trigger: ≥4 wrong-wins AND ≥2 sessions AND exposure ≥8 AND false-rate ≥20%. One
  session never qualifies.

## Recurrence watch
Any "we regressed / template X is bad" claim from a single run → run the 2×2 + LOO + geometry before acting.

## History
- 2026-06-30 run #7: 2×2 + LOO + geometry refuted the template-contamination read; recorded as the standard check.
- 2026-06-30 run #8: **88.6% REBOUND on the SAME templates** (#7 was 74.3%). Confirms run #7 was a hard
  *session* (faint queries), NOT a template regression. N=1 would have sent us recapturing A:slow for nothing.
