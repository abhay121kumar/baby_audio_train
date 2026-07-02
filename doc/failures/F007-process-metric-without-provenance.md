# F007 — Thresholds / metrics introduced without provenance (disproven gates)
**Status:** LESSON (process)
**Occurred:** runs #1–#4 (multiple proposed gates, all refuted by data)

## What happened — three gates proposed, all disproven by the data
1. **Margin gate (reject if top1-top2 < 2–3):** correct decisions had margins as low as 0.2/0.8; wrong
   decisions had margins up to 7.7 (confidently wrong). Distributions overlap → a margin gate would reject
   ~14 correct while letting confident-wrong through. DISPROVEN.
2. **Template-precision metric** (`analyze_templates.py`: nearest_other − same_mean): flagged O:loud/O:high/
   U:high as worst — yet O and U scored 7/7 that run. Over-flags because intra-class style diversity inflates
   `same_mean` (benign under min-scoring). DISPROVEN as a gate.
3. **Store-quality distance gate at enroll:** accepted-good templates cluster tight (11–21); can't cleanly
   separate a "bad" one without rejecting valid samples. Left as log-only, no gate.

## Lesson (so we don't repeat it)
Do NOT add a gate/threshold/metric without provenance from accumulated data. Log-and-observe first, then
derive a threshold only if the data actually separates good from bad. A metric that "sounds principled"
(precision, margin) is worthless if the real distribution refutes it.

## The ONE trusted action signal (so far)
The **winner-template tally across ≥2 sessions** (which template actually won wrong trials) — direct,
empirical. The recapture trigger (wrong-wins ≥4 AND ≥2 sessions AND exposure ≥8 AND false-rate ≥~20%) is
built on it. New segmentation constants (REL_K, ABS_FLOOR, GAP_S, MIN_RETAINED_S) are HONEST DEFAULTS,
explicitly flagged as un-validated until benchmark #7 — same discipline.

## Recurrence watch
Any new constant/threshold in a PR: is it data-derived or a guess? If a guess, label it and schedule the
run that validates it. Never silently bake an unvalidated threshold into a gate.

## History
- runs #1–#4: margin gate, precision metric, store-quality gate each proposed then refuted by their own data.
