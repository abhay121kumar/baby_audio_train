# /ɛ/ "EH-FAMILY" — alphabet growth track (F L M N S X)
**Opened 2026-07-05.** Box B (alphabet growth). ISOLATED from V1 core + V2 research. Product milestone this
unlocks: **NEXA learns its first consonant-family letters (7 → up to 13).** Governance: this track has a
pre-registered STOP-CRITERION (below) so it cannot orbit like V2 did.

## Why THIS family (recalling all prior experience — do NOT re-learn the hard way)
- The joint gate blocks a new letter only if it STEALS existing golden clips; stealing = nucleus collision.
  Proven: **W (distinct nucleus /uː/) adopted clean; Y & R (share /aɪ/ with I) failed/fragile.**
- Current vocab nuclei: a /eɪ/, e /iː/, i /aɪ/, o /oʊ/, u /juː/, w /uː/, y /aɪ/.
- **/ɛ/ is ABSENT from the vocab** → F/L/M/N/S/X ("ef/el/em/en/es/ex") won't collide with existing letters →
  best gate-pass odds. (ee-family collides with E, /eɪ/ with A, Q with U/W → all deferred.)
- **First batch = S, F, L** (fricatives + lateral): spectrally distinctive; **AVOID M/N first (F009: bimodal
  "mmm/em" / "nnn/en" — needs both forms, handle later).** X (/ɛks/ cluster) deferred to batch 2.
- Within-family: all /ɛ/ → distinguished by CONSONANT (whole-clip MFCC-DTW underweights this, F015) → expect
  within-family confusion to rise as we add members; adopt INCREMENTALLY (first /ɛ/ letter has no competitor).

## ISOLATION CONTRACT (do NOT mix with working code/docs — the "don't repeat mistakes" rule)
- **CODE = REUSE the blessed scripts ONLY (Rule 15 — NEVER write a new capture/train/probe script):**
  `run_train.ps1 --db baby_state_stage_eh.db <letters>` (enroll) · `run_benchmark.ps1 --db … <letters>`
  (measure) · `eval_golden.py --db …` (joint gate). Capture format = the frozen benchmark format, untouched.
- **DATA:** staging DB `baby_state_stage_eh.db` (sqlite .backup of living `baby_state_learn.db`; throwaway).
  Frozen `baby_state.db` + LIVING `baby_state_learn.db` are NEVER written during capture/train — only the
  staging DB. Adoption into living happens ONLY after gate pass, via a snapshot+copy adopt script.
- **DOCS:** this folder `alphabet/eh_family/` — ROADMAP (this), CHECKPOINT.md + FAILURES.md created when
  there are results. Do NOT edit V1 core docs or the V2 research docs.
- **Frozen (Rule 13, never touch):** recognition.py, acoustic/__init__.py, enroll_letters.py, baby_state.db,
  .vowels-v3-LOCKED, eval/golden_v1 + baseline.csv.

## FLOW (per batch)
1. `run_train.ps1 --db baby_state_stage_eh.db s f l` — enroll 7 styles each into STAGING (living untouched).
2. `run_benchmark.ps1 --db baby_state_stage_eh.db s f l` — measure (benchmark format + confusion matrix):
   does each letter self-recognize? do they confuse each other (within-family) or existing letters?
3. `eval_golden.py --db baby_state_stage_eh.db` — JOINT GATE: does adding s/f/l steal any of the 105 golden
   clips? (0 regressions required.)
4. **Adopt per-letter what passes** (snapshot living → copy that letter's rows → provenance log), defer the
   rest. Then optionally the continual-learning loop refines them across sessions.

## STOP-CRITERION (pre-registered, governance rule #2 — prevents orbiting)
- **Adopt letter L iff:** golden stays 100/105 (0 regressions, no T1) with L pooled in AND L self-recognizes
  ≥ ~70% on the benchmark (comparable to W/Y adoption bar). Else DEFER L (record why in FAILURES.md).
- **Freeze this family track when:** all 6 members attempted, OR 2 consecutive members gate-block with no
  distinct path (then the /ɛ/ family is a wall → record as a failure, move to next family or accept ceiling).
- Every capture run: trace the log, save the learning (success AND failure) to CHECKPOINT/FAILURES here.

## STATUS
- 2026-07-05: track opened, staging DB rebased from living (a e i o u w y), first capture batch = S F L.
- 2026-07-05: Batch 1 DONE. S/F/L trained + LOCKED (6/7, 6/7, 7/7). **Joint gate BLOCK all three** — each
  steals the two PRE-FRAGILE faint-slow-I golden clips (r7/r8_i_slow, baseline margin 1.2/1.3, runner-up A).
  Per STOP-CRITERION → **DEFER all three.** Nothing adopted; living untouched. See CHECKPOINT.md + FAILURES.md
  (F-EH-01). Track NOT frozen yet (1 batch; freeze needs 2 no-path blocks or all 6 attempted). Awaiting user
  decision: defer / strengthen-I-then-retry / governance gate-relax.
