# OBSERVABLE-STATE RECOGNITION (OSR) — research track  [was: "functionals of the recognition geometry"]
> CANONICAL ENTRY DOC = FRAMEWORK_SPEC.md (first-principles, domain-independent, evidence-tagged). Read that first.
> Two projects, kept separate: A = NEXA (engineering/product, conservative); B = OSR (this track, understanding).

**Opened 2026-07-06.** Box C (fundamental sensing/analysis). Runs the user's Option 2 + Option 3. Pre-registered
so it cannot drift (governance rule #2). Does NOT touch the product (L adoption / living DB / frozen recognizer).

## Motive (recalled from the last exchanges — the real question)
Every tool we use is a DIFFERENT FUNCTIONAL observing the SAME geometry:
- silhouette / within-between = **mean** statistics
- production recognition = **argmin over templates** = an **extreme order statistic**
- DTW = alignment-min · golden/hardset gates = count functionals · rep-bench = cross-session accuracy
The question is NOT "is MFCC good" but **"which functional predicts product accuracy, and do these functionals
diverge on the same representation?"** Proven already (eh-family §9): argmin(min) ≠ argmin(mean) on F (mean→F 6/7,
min→S 5/7) and on r7_i_slow (R=−0.42, min saves what mean loses). Cause UNPROVEN. This track earns/kills the
generality claim WITHOUT over-reaching.

## Two pre-registered experiments
### EXP-01 — R across failure families (Option 2)
- **R(x) = Δμ/Δmin = (μ_rival − μ_own)/(min_rival − min_own)** per query x; own=truth token, rival=nearest
  non-own by min. sign(R)<0 ⇔ min & mean DISAGREE (the F/r7 case). Also record: argmin-min == argmin-mean?
  which functional is right when they disagree?
- **Data (READ-ONLY):** golden_v1 (105, vowel families) vs living DB; eh benchmark MFCCs (S/F/L) vs staging DB;
  loop failure dumps (Y/I, A/U, U/E, I/Y…) vs living DB. NEW families (never R-tested) = everything except S/F
  and I/A that we already did → Y/I, A/E, A/U, U/O, and any loop cross-pairs.
- **Pre-registered readout:** per family — n, disagreement rate (argmin-min≠argmin-mean), and among WRONG clips
  the split R<0 (mean-would-be-right = min/tail-caused) vs R>0 (mean-level overlap).
- **DECISION (pre-registered, NOT a law until met):** if the min/mean disagreement appears in ≥3 families with
  disagreement rate materially >0 → "functional divergence is a general property of prototype recognition"
  (record as a METHODS FINDING, still hedged by n/1-speaker). If only S/F(+I/A) → it is family-specific. Either
  way: do NOT conclude a CAUSE (placement vs tail-crossing vs multimodality) — R is a 2-moment summary; the full
  object is the left-tail CDF P(D<d), noted as future work. NEVER use a mean to diagnose a min (the error I made).

### EXP-02 — Level-1 trajectory / reparametrization-invariant shape (Option 3)
- **Hypothesis (pre-registered, falsifiable):** letter identity is carried by the SPEED-INVARIANT SHAPE of the
  feature trajectory, not by pointwise frame similarity. If true, a reparametrization-invariant curve distance
  should beat DTW-MFCC specifically on the fast/slow failure family ("same path, different speed").
- **Methods (transparent, no brute force):**
  - trajectory = the (T×d) feature-frame sequence (a golden/benchmark clip IS one).
  - (a) arc-length resample to N points + Euclidean = "shape after removing speed" (cheapest).
  - (b) SRVF q(t)=β̇/√|β̇| + DP reparam = full elastic-curve distance (only if (a) shows signal).
  - baseline = the frozen DTW-MFCC (READ-ONLY).
- **Data:** golden vowel trajectories (A:slow/E:slow/U:slow are the known fast/slow failures) — LOO 1-NN,
  DTW vs arc-length vs SRVF. Then eval/v2_raw Y/I cross-session (extract features via frozen extract_features
  READ-ONLY) if (a) pays off.
- **DECISION (pre-registered):** ADOPT-worthy signal = trajectory distance beats DTW on the slow-style clips
  cross-rendition WITHOUT hurting the rest, replicated on ≥2 families. Refuted = no improvement or it only trades.
  Our own exp06 already REFUTED generic velocity/curvature features → this tests SHAPE-INVARIANCE, a different
  claim; if it also fails, the trajectory idea is downgraded, honestly.

## ISOLATION CONTRACT (don't repeat the mistakes — recalled)
- **C-DRIVE:** NEVER background / Monitor / Start-Process-detached / any C: path. Every run = a FAST FOREGROUND
  `./.venv/Scripts/python.exe <script>` that WRITES results to `research/functionals/*.log` or `logs/*.log` on E:
  and prints a short summary. If a run is heavy, SPLIT it so each call returns quickly (measured via a timing
  probe first). Leave the C: task dir alone.
- **Rule 13 (frozen):** recognition.py, acoustic/__init__.py, enroll_letters.py, baby_state.db, .vowels-v3-LOCKED,
  golden_v1 + baseline.csv — reused READ-ONLY only. NO edits. Living baby_state_learn.db never written.
- **Isolation:** all code/docs live in `research/functionals/`. Imported by NOTHING in product. New failure/finding
  records here, not in product docs. The eh-family track + L adoption are untouched.
- **Discipline:** pre-register criteria (above) BEFORE running; report with confidence + n caveats; state 7-point
  where a claim is made; NO single-run causal attribution (F008); NO functional-substitution (don't diagnose a
  min with a mean); build only the abstraction the data demands (F007/F008 process lesson).

## NEW-FAMILY REQUIREMENT (user, 2026-07-06)
- The formulas (EXP-01/02) must be tested on BOTH trained families AND a genuinely UNTRAINED family, using REAL
  live voice (not existing data). Chosen untrained family = **/eɪ/ glide: J, K, H** (never trained; diphthong glide
  = purest trajectory test; pairs with /aɪ/ I,Y for R).
- Capture (isolated, blessed scripts only, Rule 15): staging DB `baby_state_stage_jkh.db` (= sqlite .backup of
  living, so trained families ride along) → `run_train --db …_jkh j k h` (templates) →
  `run_benchmark --db …_jkh --save-raw eval/jkh_raw --dump-all j k h` (query renditions: raw + MFCC + confusion).
  Frozen recognizer + living `baby_state_learn.db` NEVER written. `eval/jkh_raw` is a NEW isolated raw dir.
- DTW timing measured = 4.55 ms/call → chunk every compute run < ~20 s (foreground, E: logs, no C: spill).

## STATUS
- 2026-07-06: track opened, charter pre-registered. Timing probe done. New family J,K,H captured LIVE
  (train-20260706-082741: K,H locked 7/7; J 5/7). EXP-01 + EXP-02 RUN via LOO on baby_state_stage_jkh.db.
- **RESULT (see RESULTS.md): EXP-01 CONFIRMED + GENERALIZES** (min/mean functional divergence 33% across many
  families, 43% on new jkh; recorded as hedged methods finding, cause NOT concluded, cross-session pending).
  **EXP-02 REFUTED on its pre-registered metric** (arc-len speed-invariant shape WORSE than DTW on slow clips;
  overall +2 clips = noise; SRVF-resampled poor). Trajectory Level-1 downgraded; Level-2 ill-posed at n=7.
- 2026-07-06: EXP-03 DYNAMICAL LAW (Koopman/DMD spectrum) added + RUN (within-session exp03 + cross-session
  exp03b on v2_raw). **Falsified EXACTLY: "identity = spectrum of a single LINEAR AUTONOMOUS operator"** (near
  chance: within 15%, cross-session 24.5% vs DTW 59.2%; not rate/session-stable). NARROWED 2026-07-06 (user
  caught 3 over-reaches): NOT "dynamics are generic" (only one linear operator's spectrum is); target vs law is a
  FALSE dichotomy (target = attractor of F); A is compressed-from-position, not position-free. H1 nonlinear / H2
  forced / H3 hybrid remain OPEN. Convergent falsifiable lead = SEGMENT/REGIME-switching (onset/nucleus/coda),
  which is also the onset-positional lead and the HMM formalization — TEST, don't assume.
- 2026-07-06: EXP-04 SEGMENT/REGIME test RUN (Y/I, J/K, S/F; 2-way LOO per regime vs whole). General hypothesis
  NOT supported (1/3), but **the wall DECOMPOSES**: Y/I onset-localized CONFIRMED (70→85% onset33); S/F 2-way
  92.9% (NOT a representation wall — it's multi-class placement, Option-1 lever); J/K genuinely hard (no regime
  beats whole). Surviving concrete lever = onset-weighted positional matching for /aɪ/ (Y/I). See RESULTS.md.
- FUNCTIONALS TRACK Phase-1 COMPLETE (EXP-01..04). Net: EXP-01 min/mean divergence general (finding, cause open);
  EXP-02 global-distance variants ≤ DTW; EXP-03 single-linear-operator law rejected (H1/H2/H3 open); EXP-04 wall
  decomposes (Y/I onset lever; S/F placement; J/K hard). No product touched.
- 2026-07-06: PHASE I CLOSED (PHASE1_COMPLETE.md) — "FIRST VERSION of the framework complete", NOT "theory
  complete" (frameworks evolve under replication). PHASE II OPENED (PHASE2_CHARTER.md) = VALIDATION, capture-gated;
  RULE: no more same-dataset EXP-28+ (risks dataset-properties not speech). Language: observable/operator, not
  "feature." Inverted (operator-primary) atlas built. Next real work = T1 internal replication (different-day
  session) vs the pre-registered predictions.
- 2026-07-06: EXP-16..27 (voicing / Jacobian / GPD / atlas / orthogonalization / invariant / TKEO / K-norm / S-F
  centroid).
  Deliverable = the GENERATOR COORDINATE ATLAS (ATLAS.md): 3 physical subspaces (consonant=voicing, glide=transition,
  vowel=formant), ~6-7 independent coordinates (variance != discrimination), NO strong global invariant (identity is
  multi-local), nuisances (rate/pitch/loudness) confirmed 3 ways. One validated discriminative coordinate: voicing
  for J/K (86% vs MFCC 50%, single-session). Frontier now = REPLICATION (cross-session/cross-speaker) = a data
  (capture) phase, not more single-session analysis.
- Product status frozen for the duration: L NOT yet adopted (awaiting user go, deliberately paused per user).
