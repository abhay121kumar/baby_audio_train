# /ɛ/ EH-FAMILY — CHECKPOINT (living ledger)
Isolated Box-B track. Frozen core + V2 research untouched. Only `baby_state_stage_eh.db` (throwaway) written.

## 2026-07-05 — Batch 1 (S F L): trained + joint-gate BLOCK on all three. Nothing adopted.

### 1. Enrollment / training (run_train --db baby_state_stage_eh.db s f l), log train-20260705-214119
- All three LOCKED in Phase 2: **S 6/7, F 6/7, L 7/7.** Staging DB = living (a e i o u w y) + s f l, 7 styles each.
- Phase-1 confusions seen: **S↔F within-family fricative confusion** (expected — both /ɛ/, distinguished by the
  consonant, which whole-clip MFCC-DTW underweights, F015). L cleaner (lateral is spectrally distinct).
- Capture health: mostly healthy; a couple of loud-style clips clipped to peak 1.0 (F:loud, L:loud) — minor,
  did not block locking. No fragment/segmentation failures (2B/2C trim working).

### 2. Joint gate (eval_golden --db baby_state_stage_eh.db) = BLOCK
- Family pooled: **99/105, weighted 96.5%→94.9%.** Regressed `r7_i_slow` + `r8_i_slow`; fixed `r7_u_low`; 0 T1.
- Per-letter attribution (.tmp/eh_perletter_gate.py):
  | letter | golden | weighted | regressed | fixed | verdict |
  |---|---|---|---|---|---|
  | +S | 100/105 | 95.9% | r8_i_slow @16.6 | r7_u_low | DEFER (0-reg rule) — **net golden FLAT** |
  | +F | 100/105 | 95.9% | r8_i_slow @17.6 | r7_u_low | DEFER (0-reg rule) — **net golden FLAT** |
  | +L | 99/105 | 94.9% | r7_i_slow+r8_i_slow | r7_u_low | DEFER — net golden −1 |

### 3. Root-cause check (the important finding) — the blockers were PRE-FRAGILE
- Baseline margins of the stolen clips in the LIVING db (before any /ɛ letter):
  - `r7_i_slow`: winner I margin **1.2** (I 16.4, **A 17.6**, W 19.4)
  - `r8_i_slow`: winner I margin **1.3** (I 18.1, **A 19.3**, W 19.8)
- Both are the weakest faint/slow-I clips (F004), already ~1.2–1.3 from flipping to **A**. Any new letter with a
  template landing in the 16–18 band steals them. **This is NOT an /ɛ-vs-/aɪ nucleus collision** (S/F/L are /ɛ/,
  distinct from I's /aɪ/) — it is the golden set carrying two razor-thin faint-I clips at the I/A boundary.

### 4. Verdict (per pre-registered STOP-CRITERION: 0 regressions AND weighted non-decreasing)
- **DEFER all three.** L clearly (net −1). S/F borderline (net golden FLAT at 100/105; only the strict
  per-clip 0-regression rule blocks them — they trade a fragile faint-I for a faint-U they FIX).
- Same wall shape as **R** (Phase-A): the conflict is with WEAK faint-I renditions, not the letter's nucleus.
  Consistent across R and the entire /ɛ family → the recurring lever is **strengthen I's faint/slow coverage**,
  not force the new letter in.

### 5. Unblock lever = the continual-learning LOOP (self-learning) — plausible, NOT guaranteed
- If I robustly owns r7/r8_i_slow (margin > ~1.6 over the /ɛ letters), S/F stop stealing them → S/F adopt.
- The loop (`run_loop --learn`) strengthens live faint/slow-I renditions across sessions (golden-gated).
- **Honest caveat (F014):** the loop learns from LIVE captures; r7/r8_i_slow are FROZEN old recordings — live
  learning may not cover those exact frozen renditions (it didn't fully for R in Phase-A). Try, then re-gate.

### 6. State after this batch
- Frozen `baby_state.db` + LIVING `baby_state_learn.db` (a e i o u w y) UNCHANGED. Only staging written.
- Nothing adopted. Awaiting user decision (see FAILURES.md options). Track NOT frozen (1 batch attempted; the
  freeze rule needs 2 consecutive no-path blocks or all 6 members attempted).

### 7. Per-template selection (the Y-method) — does dropping the thief template pass the gate? (2026-07-05)
- Same mechanism that got Y adopted (drop y:quiet, y:fast → gate passed). Measured per letter (read-only):
  | letter | drop | keep | I-clip margin after drop | robustness |
  |---|---|---|---|---|
  | L | 1 thief | 6/7 | r7 19.2 vs 16.4 = +2.8 · r8 20.0 vs 18.1 = +1.9 | **clean** (like a real adoption) |
  | F | 1 thief | 6/7 | r8 18.5 vs 18.1 = +0.4 | borderline |
  | S | 2 thieves | 5/7 | r8 18.2 vs 18.1 = +0.1 | fragile (≈ tie; worse than Y) |
- Verdict: all three CAN pass the golden gate Y-style, but only **L** adopts with healthy margins. F is thin,
  S is a coin-flip (will likely flip back on any faint I). Dropping templates cannot create new steals (fewer
  templates = less reach) and S/F/L only ever stole the i_slow clips → reduced sets give 100/105, 0 regressions.
- Cost of the drop (like Y): removes coverage of the dropped styles (the thieves are S/F/L's own faint/slow
  renditions) → the live benchmark measures whether self-recognition survives.

### 8. Benchmark RESULT (log debug-20260705-224057), 2026-07-05 — L clean, S weak, F collapsed
- Self-recognition (staging DB, S F L all present, 7 styles):
  | letter | score | errors | verdict |
  |---|---|---|---|
  | **L ("el")** | **6/7 = 86%** | only fast→A | STRONG (W-class) |
  | **S ("es")** | **3/7 = 43%** | high→Y, loud→F, fast→F, slow→L | weak + scattered |
  | **F ("ef")** | **1/7 = 14%** | 6 of 7 heard as S | COLLAPSED into S |
- **Headline = F↔S collapse (F015 confirmed live):** S/F share /ɛ/ + differ only in the fricative (whole-clip
  MFCC-DTW underweights it) → F absorbed by S (asymmetric: F→S ×6, S→F ×2). **Two fricatives cannot coexist**
  in the vocab under this engine; at most one, alone. Caveat: F's 1/7 is inflated by S being present.
- **DECISION (guided by the Y lesson — clean adoption only, no waivers):**
  - **L → ADOPT** (6/7 clears the ~70% bar; clean gate drop-1-thief +1.9/+2.8; golden 100/105, 0 reg). W-class,
    not Y-class. The one fast→A edge → loop refinement AFTER adoption. **This would be letter #8.**
  - **S → DEFER** (43% + golden margin +0.1 = worse than Y's floor; forcing it = another unreliable Y).
  - **F → DEFER** (collapses into S; only ever adopt one fricative, alone).
- **Y-precedent note (user-confirmed 2026-07-05):** CLAUDE.md records Y adopted by governance WAIVER, "NOT
  because Y reached target accuracy," 90% bar "consciously WAIVED," Y/I an ABLATION-SUPPORTED representation
  wall. We do NOT repeat that here — S/F stay deferred; only the merit-passing L adopts.
- **Pending user GO to adopt L** (writing to living baby_state_learn.db = governance step). Adopt = snapshot
  living → copy L's 6 non-thief templates → provenance log → verify golden 100/105, 0 reg → seed token_mastery.

### 9. Min-vs-mean FUNCTIONAL DIVERGENCE — FINDING (cause OPEN), NOT a law (2026-07-06)
- **Proven on our data:** on ONE fixed representation/templates/queries, argmin(min-DTW) and argmin(mean-DTW)
  can pick DIFFERENT classes.
  - F queries: mean-winner F in 6/7, min-winner S in 5/7 → scored by MEAN F=6/7, by MIN (production rule) F=1/7.
  - r7_i_slow: R=(μ_rival−μ_own)/(min_rival−min_own)=−0.42 → min picks I (correct), mean picks A → here MIN
    SAVES a clip mean would lose (mirror of F). r8_i_slow: R=+3.72 (agree). ⇒ divergence is **bidirectional +
    clip-specific**, and appears in a 2nd family (I/A), not S/F-only.
- **RETRACTED my earlier "F is placement-dominated"** — that used μ (a mean) to diagnose a min failure = the same
  functional-substitution error I flagged in the advisor. What is proven = the functionals diverge; the CAUSE
  (placement vs left-tail crossing vs multimodality vs curvature) is UNPROVEN. E[min D]=f(N,Σ,manifold,...), not
  f(placement) alone (user's correction, 2026-07-06).
- **Do NOT switch scorer to mean:** r7_i_slow proves mean would BREAK correct clips (consistent with prior
  min>mean vowel result). `min` is sound; it is just a min.
- **R is a 2-moment summary; the correct object is the left-tail CDF P(D<d).** PRE-REGISTERED test (NOT run):
  compute R across ALL failure families (golden + loop failure dumps) → if the sign pattern repeats it is a
  general property of prototype recognition; else S/F-specific. ONLY then consider a methods lesson. NOT a law yet.
