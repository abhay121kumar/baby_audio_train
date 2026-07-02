# F005 — "min-scoring poisons recognition" → switch to mean-3  (DISPROVEN)
**Status:** CLOSED — disproven. KEEP `min`. Do not re-open without NEW full-set evidence.
**First raised:** run #3 (I:loud)   **Disproven:** run #6 full-set re-score (2026-06-30)

## Hypothesis (what we believed)
Token score = `min` distance over its templates ([core/domain/recognition.py:50]), so a single outlier
template can "steal" a query that belongs to another class. Proposed fix: aggregate with `mean-3-nearest`.

## Evidence AGAINST (proof)
Full-set offline re-score of run #6's 35 dumped query MFCCs (`.tmp/rescore_all.py`, read-only):
```
min     31/35   (= live, validates harness)
mean2   29/35   0 recoveries, 2 regressions (i_low, u_slow)
mean3   29/35   0 recoveries, 2 regressions
median  23/35   8 regressions
trimmed 25/35   6 regressions
```
Every alternative is strictly WORSE. `mean-3` fixes nothing the live run got wrong and breaks 2 it got right.

## Root cause of the mirage
The earlier "mean-3 neutralizes 5/7" came from re-scoring ONLY the 7 failures (run #5) — a biased sample
(see F006). Also: per-style templates are deliberately diverse (organize by energy, not one cluster), so a
token's MEAN distance is inflated by its far styles. Averaging punishes that diversity; `min` is correct.

## Decision
KEEP `min`. Matcher weight downgraded from ~40% to **~5% (not actionable)**. The real cause is front-end (F003/F004).

## Lesson (so we don't repeat it)
The "I:low→U = matcher poisoning" framing was wrong: on a degraded capture, `min` is *correctly* reporting
the nearest surviving template. Class-mean comparisons are misleading when distances are large.

## Recurrence watch
If anyone proposes a scorer change again: it MUST be validated on the FULL query set (--dump-all +
rescore_all.py) with recoveries ≥ regressions. Failure-only evidence is inadmissible.

## History
- run #3: I:loud caught 3 wrongs → looked like poisoning. Did NOT recur run #4.
- run #5: failure-only re-score made mean-3 look great (5/7).
- 2026-06-30 run #6: full-set re-score killed it. Closed.
