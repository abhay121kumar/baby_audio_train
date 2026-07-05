# F017 — The learning gate approved a memory it never tested: simulation/commit skew + ungated eviction destroyed proven learning
**Status:** FIXED (2026-07-04, same day). **Found:** loop-20260704-160808 sleep consolidation.

## Symptom
Loop session (38 turns, learning armed): 8 candidates, gate kept 5, discarded 3 — all verdicts looked
correct. But the report-only hardset line read **`HARDSET: 2/2 -> 0/2`**: the two proven faint-U clips
(h1_n16/n17 — the July-3 "correct her once, next time she understands" milestone) regressed to their
pre-learning behavior (heard A). **Proven learning was silently destroyed by new learning.**

## Root cause — TWO defects compounding
1. **Simulation/commit skew (the learner's own Rule-14 violation):** `gate()` simulated the candidate by
   PURE ADDITION (`trial[truth] = list + [blob]`), but `make_commit()` used `upsert_bounded(max_n =
   n_styles + LEARNED_CAP)` which EVICTS the oldest learned template when over cap. The gate approved a
   pool that was never going to exist; the harm (removal of proven templates) was never simulated.
   `consolidate` then carried the addition-only pool forward (`enrolled = d["trial"]`), compounding the
   divergence for every later candidate. Also observed: keep #3 evicted keep #1 WITHIN the same session
   (gate said "5 kept"; storage held 2 learned Y).
2. **Hardset blindness (F014 materialized as damage):** G3 gates on GOLDEN only; golden has no faint-U
   clips, so the eviction of the faint-U coverage was invisible to the gate. The hardset — built
   precisely to see what golden cannot — was REPORT-ONLY, so it watched the damage happen.

## Evidence
- DB: `u:learned-1783161802967/-829932` created 07-04 16:13 (today's keeps); the July-3
  `u:learned-1783024091858/-125800` GONE. Y: 2 learned stored though 3 were "kept".
- Hardset detail post-session: h1_n16/n17 `truth U heard A` = exact frozen-era behavior.
- Repair: restored the July-3 learned U from snapshot `y-adopt-post-160650`, deleted today's 2 learned U
  -> hardset back to 2/2, golden 100/105 GATE PASS (today's 2 learned Y verified innocent and kept).

## Fix (shipped same day, +5 regression tests, 264 pass)
- **`simulate_commit_pool()` (pure):** builds the EXACT post-commit pool including the eviction
  (replicates upsert_bounded's victim rule: learned share a duplicated role at the lowest quality ->
  oldest learned evicted). The gate now judges the memory that will actually exist.
- **G6 — hardset non-decrease guard:** `gate()` blocks any candidate whose committed pool lowers the
  hardset score. Session-disjoint (a session's failures are promoted AFTER its consolidation) -> no
  circularity. NOTE: G6 is COUNT-based (net non-decrease) — it permits fix-3-break-1 trades; a per-clip
  0-regression variant was considered and deferred (golden already enforces 0-regression cross-token;
  the hardset is the frontier set where gated churn is acceptable).
- **Ground-truth reload:** after every commit, `consolidate` re-reads the pool from the DB
  (`db_reload_fn`) instead of trusting the simulation — simulation drift can never compound again.
- Hardset GROWN with today's failures (F014 mechanism): +10 clips (h2_*: the U->E ×5 family, Y->I ×3,
  A->E ×1) -> baseline 5/12.

## What the grown hardset immediately revealed (the "is learning effective?" answer)
The 2 kept Y templates (turns 20/23) **FIX 3 held-out Y failures from the same session** (h2_y_n1/n12/n30
now heard Y — they were heard I live). "fixed=0 on golden" NEVER meant useless (F014). Learning IS
effective; it was the eviction that made the session net-negative. With F017 fixed, effectiveness is now
measurable per candidate via the G6 hardset line.

## Open consequence — RESOLVED same day (cap 2 -> 4, log-justified)
LEARNED_CAP=2/token proved to be a real capacity ceiling exactly as predicted: the very next session
(loop-164507) showed **U candidates with golden fixed=1 (weighted 304->305) DISCARDED solely because both
U slots held proven hardset-load-bearing coverage** ([13] t29, [15] t31: hardset 5->4 on eviction). Good
learning refused by slot contention = the justification. **LEARNED_CAP raised 2 -> 4** (safe post-F017:
every admission golden+hardset gated, every eviction simulated; bound finite). Same session also proved
the G6 guard live: 3 Y candidates blocked at hardset 5->2/5->3 (the exact yesterday-catastrophe, now
impossible) and the final hardset held 5/12 -> 5/12 with proven clips intact.

## Second resolution (2026-07-04 evening): EVICTION POLICY upgraded to LEAST-LOAD-BEARING (C3)
Positive controls (advisor-demanded, `logs/gate-control-20260704.log` + `gate-control2-20260704.log`):
- Control 1 exposed that at a FULL learned cap, oldest-first eviction makes EVERY new commit evict the
  oldest learned template — and U's oldest was its most load-bearing (hardset loads 9/3/0/1) -> U
  learning FROZE at cap-4 exactly as it had at cap-2. Raising the cap again = whack-a-mole.
- **Pre-registered C3 test: evict the LEAST-load-bearing learned template instead -> the U->E fixer
  passes: keep=True, golden 0 regressions, hardset 48->54 (fixes all six U->E clips), 0 clips broken.**
- Shipped: `plan_commit()` returns (exact post-commit pool, victim id); victim = fewest hardset wins
  (`learned_loads` winner-attribution), ties -> oldest; consolidate passes the SAME victim to commit
  (lockstep — the gate's simulated eviction IS the committed eviction); `make_commit` deletes exactly
  that victim (upsert_bounded cap kept as backstop). C1b control (free slot, near-dup): keep=True 0/0/0
  -> the gate provably passes good candidates; the 0/12 session was correct freezing, not a broken gate.

## Lessons (general)
- **A gate must test the EXACT state its commit produces** — simulate the write, or re-read after it.
  (This is Rule 14 / F012's preprocessing-contract law, applied to the learner's own memory.)
- A safety metric that only REPORTS (hardset pre-F017) will eventually watch the thing it was built to
  prevent. Promote watch-metrics to gates once they have provenance.
- Bounded memory + ungated eviction = catastrophic forgetting by design, no matter how good the
  admission gate is. Admission and EVICTION both need gates.
