# NEXA V2 — Alphabet Representation Engine — PLAN v0 (2026-07-03)

> Phase shift: V1 -> V2. Decision (user): full A-Z is the goal. V1 (whole-clip MFCC+DTW) has reached its
> ceiling at 6 letters; the remaining 20 need a REPRESENTATION change, not tuning. This is a PLAN — no V2
> code until the plan is agreed. Isolated from the frozen V1 engine (Rule 13); E: only (Rule 1); gate-guarded.

## Why V1 is done (evidence, not opinion — every cheap path independently refuted)
| layer | attempt | result |
|---|---|---|
| template | more templates / continual learning for R; strengthen faint I | FAILED (R still steals i_low/i_quiet) |
| template | re-enroll clean R (remove clipping) | FAILED (margins healthy, still steals) |
| DTW | onset-weighted DTW 2x/3x (V2-A tweak) | FAILED (0/5 flipped; body dominates) — F015 |
| DTW | coda / delta-boundary emphasis | FAILED (Q1/Q2/Q3) — F011 |
| feature | keep-C0 26-dim | FAILED — F011 |
| signal | clipping removal (skip LOUD) | helped margins, did NOT solve the wall |
Bottleneck is now REPRESENTATION: whole-clip DTW underweights temporally-localized discriminative cues
(onset/burst) — F015 general principle.

## The three buckets (from the evidence)
1. **V1-solvable** (identity spans most frames): A E I O U W — SHIPPED, frozen.
2. **Borderline / low-SNR-unstable**: R (separable clean, steals faint I) — needs V2 robustness.
3. **Structural wall** (identity in a short onset/burst): Y, Q, J/K/H, and the /iː/ E-set
   (B C D G P T V Z) — the nightmare group (bursts/fricatives). Pure V2.

## V2 goal (one sentence)
Represent the consonant/onset/burst information that MFCC + whole-clip DTW loses, so letters whose identity
is temporally localized become separable — WITHOUT breaking the V1 vowels (golden 100/105) and keeping the
gate/provenance/continual-learning discipline.

## Prerequisite: a NEW capture dataset (Rule-30 exception, scoped to V2 research)
V1 stores FEATURES ONLY (Rule 30) — so NEW features (ZCR, spectral, formants) and neural inputs CANNOT be
computed from stored data. V2 REQUIRES new captures that RETAIN RAW AUDIO (or mel-spectrograms) for
experimentation. Scoped exception: raw audio kept ONLY in an isolated V2 dataset dir on E: (`eval/v2_raw/`),
never in the V1 DBs. Protocol:
- Hard sets, minimal pairs first: **Y vs I**, **Q vs U/W**, **J/K vs A**, then the **E-set** (B/C/D/G/P/T/V/Z).
- Many samples/letter across renditions + MULTIPLE SESSIONS (avoid the same-session leakage of F014/F008).
- Reuse the CANONICAL BENCHMARK format via `run_benchmark.ps1 --save-raw <DIR>` (a FLAG on the blessed
  `train_letters` — NOT a new capture script/format; see Rule 15). It renders the exact benchmark screen
  and saves each typed-confirmed raw window to the isolated V2 dataset dir.
- Label + freeze into a V2 golden/hardset the SAME way as v1 (features/audio, disjoint train vs eval).

## Experiment plan — MEASURE-FIRST, let the data pick (do NOT commit to neural on theory)
Run BOTH on the SAME new dataset, judge on the FULL joint pool (never a 2-token vacuum — F008/F010):
- **V2-feat (handcrafted, cheapest, most interpretable/deterministic — try FIRST):** MFCC + delta + **ZCR +
  spectral centroid + spectral flux + onset/burst energy ratio (+ optional formants/anti-formants)**. Test:
  does it separate Y/I, Q/U, J/K/A on LOO + the joint golden pool? Answers the open question from V2-A's
  refutation: is the /w/ /burst signal even IN the signal at a simple-feature level (Case 2) or truly lost
  (Case 1)? Lightweight, CPU-local, explainable — matches NEXA's philosophy.
- **V2-nn (tiny neural embedding — if handcrafted hits the wall):** mel-spectrogram -> small CNN/CRNN ->
  32-64d embedding, contrastive/triplet loss (torch is already in the venv via faster-whisper). Learns onset
  importance automatically; likely required for the E-set (burst distinctions are highly nonlinear). Cost:
  a dataset + training + less interpretability -> use ONLY where V2-feat fails.
- Decision by DATA + the gate, not by theory. Keep DTW as the matcher if V2-feat wins; the neural path
  replaces the feature+matcher for its family only.

## Architecture: HYBRID (recommended; preserves V1's strengths)
```
audio -> coarse NUCLEUS-FAMILY router (vowel / consonant-sensitive; a GROSS class, far easier than per-letter)
   |-- easy family  -> V1 engine (FROZEN MFCC+DTW, golden 100/105)      -> letter
   |-- hard family  -> V2 engine (feat or neural, per experiment result) -> letter
                                   -> decision gate (accept/reject/uncertain)
```
- Router on the nucleus is a coarse classification (NOT the rejected per-letter circular router).
- V1 stays FROZEN + owns its 6 letters; V2 owns the consonant-sensitive ones; keep the golden/hardset gate,
  provenance, and the continual-learning loop across both.

## Success metric (same gate philosophy)
Before ANY V2 letter adopts: V1 golden = 100/105 (untouched) AND V2's own golden/hardset >= threshold AND
no existing token stolen on the FULL pool AND CW <= 1%. Snapshots + provenance + rollback as in V1.

## Dead paths — do NOT retry (all refuted)
DTW onset-weighting / coda-emphasis / keep-C0 / more-V1-templates / margin-threshold hacks. These are the
wrong layer. V2 = new representation + (if needed) neural, on new captures.

## Non-goals for v0
No V2 code yet. No touching the frozen V1 engine. No neural before the handcrafted-feature measurement (unless
the E-set is attacked directly, where neural is expected). No 2-token vacuum claims (F008).

## V2 KILL CRITERIA (advisor addition — prevents endless handcrafted-feature drift)
Set a HARD stop on the handcrafted (V2-feat) track so we don't tweak features for weeks:
- **Stop V2-feat and go V2-nn if:** >=3 serious feature sets tested AND Y/I still < ~95% on the joint
  golden/hardset gate, OR any V2-feat set regresses V1 golden. Then `V2-feat = CLOSED`, `V2-nn = mandatory`.
- No stubbornness: a fast, clean escalation is a SUCCESS (it answered "handcrafted can't"), not a failure.
- Same rule per family: if a family fails V2-feat in <=3 iterations, it goes neural — do not grind.

## Per-family expectations (advisor; set expectations, judge by data)
- **Y / I** (`/w/` glide, has low-freq structure/formant transitions): V2-feat ~40-60% chance -> the RIGHT
  first experiment (cheap, decisive on World-1 vs World-2).
- **Q vs U/W** (`/kj/`): ~30-50% -> try after Y/I.
- **J/K vs A** (`/eɪ/`, short onset): hard -> handcrafted may struggle.
- **E-set B/C/D/G/P/T/V/Z** (plosive burst / fricative micro-timing): **neural almost certainly required**
  (nonlinear microsecond transitions = where tiny CNNs shine) -> may go V2-nn directly.
- "World-1 (signal exists, MFCC hid it) -> handcrafted may work, keep it local/deterministic; World-2 (signal
  too nonlinear) -> neural." Y/I answers which world we're in.

## Router timing (advisor caution — do NOT build early)
Do NOT implement the nucleus router / engine-selection until V2 behavior is known. Research V2 in isolation
first (capture -> feature/neural experiment -> gate). The hybrid router is an INTEGRATION step AFTER a V2
engine earns its way through the gate — not now.

## V2 CAPTURE SESSION 1 (2026-07-04, benchmark-20260704-000150) — Y/I raw dataset, via `--save-raw`
First V2 capture, using the fixed path `run_benchmark.ps1 --db baby_state_learn.db --save-raw eval/v2_raw y i`
(benchmark format + raw sink, NO new script — Rule 15). Collected 7 Y + 7 I raw clips (7 styles each) into
`eval/v2_raw/{y,i}/*.npy`. Capture clean: peaks 0.099-1.0, **0 faint** (no F004 confound).
- **I (enrolled) = 6/7** vs the living pool (only I:slow->W, margin 1.3) — consistent with golden 100/105.
- **Y (not enrolled) SCATTERED, did not collapse onto I: Y -> I x3, O x3, A x1.** Diphthong /aɪ/ sweeps ->
  whole-clip DTW averages the trajectory to DIFFERENT monophthongs per rendition (Y_low/quiet/slow->O,
  Y_fast->A, Y_normal/high/loud->I). This is F015 from the query side; confirms "add a Y template" won't
  cleanly fix it -> the right target for V2-feat.
- **CAVEAT (Rule 11 / F008):** n=7/class, SINGLE session -> directional only; same-session leakage can
  inflate LOO separability. A 2nd-session (different day) held-out set is required before any conclusion.
- 2 leftover `y_*_1.npy` from deleted pre-fix runs exist; excluded from the clean matched 7+7 set.

## V2-FEAT EXPERIMENT #1 (2026-07-04, `.tmp/v2feat_yi.py`, offline, frozen untouched) — INCONCLUSIVE + 2 real flaws found
LOO 1-NN Y-vs-I (chance 50%, n=7/class, single session): **(A) MFCC 24d = 85.7%** · **(B) handcrafted 5d
[ZCR/centroid/flux/bandwidth/energy] = 71.4%** · **(C) concat = 85.7%**.
- **FLAW 1 — I fell into the 2-TOKEN VACUUM the plan/F010/F008 explicitly warn against.** A 2-way Y-vs-I LOO
  is NOT the real task; even the MFCC 86% is a vacuum illusion (Y's real collision is FULL-POOL — it scatters
  to O/A/I when competing with all vowels, NOT a 2-way Y/I mixup where MFCC already gets 86%). Absolute numbers
  here do NOT transfer to the alphabet.
- **The one signal that survives the flaw (comparative, less vacuum-sensitive):** this handcrafted set did NOT
  beat MFCC even in the EASY 2-way (71<86) -> NO positive World-1 signal from feature set #1. NOT a kill (kill
  = >=3 sets; and this set omitted FORMANTS/LPC — the classic /w/-glide vs /aɪ/ discriminator — so it's the
  weak feature set, not the strong hypothesis).
- **FLAW 2 — STRUCTURAL BLOCKER (Rule 30):** a proper FULL-POOL V2-feat test is IMPOSSIBLE on existing data —
  golden_v1/DB store MFCC features ONLY, so V2-feat CANNOT be computed for the competing tokens A/E/O/U/W.
  Full-pool V2-feat REQUIRES raw-audio capture of the ENTIRE competing set, not just Y/I.
- **=> Next experiment must be: (1) capture the FULL living set (A E I O U W) + Y raw via `--save-raw`, 2
  sessions for a held-out split; (2) feature set #2 = FORMANT/LPC trajectories (acoustically-motivated); (3)
  score on the FULL pool, never 2-way.** 7-point recorded; frozen engine + all DBs untouched.

## V2 DIAGNOSTIC — WHERE is the Y/I info lost? (2026-07-04, `.tmp/v2_where_lost.py`, offline, frozen untouched)
Answers advisor Q1-Q4 + the representation-vs-matching split. n=7/class single session -> DIRECTIONAL.
- **SANITY:** fast-DTW reproduces frozen 2-way LOO = 85.7% (analysis DTW == production semantics).
- **On THIS DATASET, DTW is not the limiting factor (key; wording softened per advisor 2026-07-04):**
  representation-only, NO alignment, **mean-pool 1-NN = 85.7% == DTW 85.7%**. Temporal alignment added
  nothing over a time-averaged MFCC vector on this data -> the Y/I info that exists is in the STATIC
  representation; the matching step neither added nor lost it HERE. (frame-Fisher-LDA 64.3% = weaker linear
  frame model, expected.) **=> on current evidence the V2 lever is REPRESENTATION, not a new matcher**
  (Explanation C "DTW loses it" unsupported on this 2-way/session; could differ on other
  speakers/days/mics). Softens F015: "onset lost by whole-clip DTW" is not the mechanism here.
- **Discrimination is FRONT-LOADED (Q3):** onset 0-20% LOO = 85.7%, mid 20-60% = 85.7%, **coda 60-100% = 50%
  (chance)**. The coda (both letters end in /ɪ/) is identical; all Y/I info is in onset+mid. Consistent with an
  onset cue — but whole-clip already captures it (onset-only == whole), so onset-WEIGHTING won't help (matches
  the earlier V2-A refutation).
- **Y is MULTIMODAL (Q1, Rule 11 confirmed):** 2-means splits Y 4/3 (fast/high/loud/normal vs low/quiet/slow);
  between/within ratio 0.21 is UNRELIABLE (single-centroid invalid). **Q2: mean Y<->Y 27.4 > Y<->I 24.4** — a Y
  clip is on average CLOSER to I than to other Y renditions -> Y is not a compact class; it overlaps I and (full
  pool) O. nearest-neighbor still gets 86% only by finding sub-cluster partners. **=> Y must be modeled
  multi-prototype** (min-DTW already supports it; the work is enrollment/coverage).
- **EXPL-A (vacuum):** Y full-pool scatter reproduced offline = {A:1, I:3, O:3} (matches benchmark); I full-pool
  6/7 == I 2-way 86% -> the vacuum effect is small for the well-separated I, large for the multimodal Y.
- **EXPL-B (leakage modest):** I->I same-session 15.5 vs I->enrolled-I cross-session 17.7 (~+2 only); Y->I same
  24.4 ~= cross 24.3 -> 86% is NOT mostly a same-session artifact; Y genuinely sits ~24 from I (near reject 25).
- **Q4:** top Y/I dims = C8 1.84, C10 1.64, C7 1.33, C2 1.03 (higher-order STATIC cepstral detail); deltas
  mostly absent -> dynamics/trajectory don't carry it (consistent with mean-pool==DTW).
- **DEFENSIBLE CONCLUSION (advisor wording):** the end-to-end MFCC+DTW recognizer fails on Y in the full pool;
  diagnostics ISOLATE the cause to the REPRESENTATION (static MFCC), NOT the DTW matcher, and show Y is
  multimodal + overlaps I. The next lever is (a) a representation that captures the onset /w/ cue more
  discriminatively than MFCC (feature set #2 = FORMANT/LPC trajectories) and (b) multi-prototype Y — judged on
  a FULL-POOL, MULTI-SESSION dataset. NOT a matcher change. Still n=7/single-session -> needs a 2nd session.

## V2 DIAGNOSTICS #2/#3 (2026-07-04, `.tmp/v2_diag_yi.py` + `.tmp/v2_diag_golden.py`, advisor-directed) —
## the CENTERPIECE finding: STYLE is the hidden variable; multimodality is UNIVERSAL
Advisor issues 1-5 all accepted + acted on (softened DTW wording; extended slices; non-Gaussian metrics;
the per-clip distance matrix). All offline, frozen untouched.
- **SLICES (issue 3):** Y/I 2-way LOO by window: 0-20% 85.7 · 0-40% 85.7 · 0-60% 85.7 · **20-60% 85.7** ·
  40-100% 64.3 · 60-100% 50.0. **The cue is NOT confined to the onset — the 20-60% transition ALONE carries
  it fully**; it decays through 40-100% and is dead in the coda (shared /ɪ/). Advisor's "cue extends into
  the transition" CONFIRMED.
- **CLUSTER (issue 4, no Gaussian assumption):** silhouette(Y|I, DTW) = **0.126** — the CLASSES barely
  separate as wholes even though NN accuracy is 86% (NN exploits sub-cluster partners; accuracy hides weak
  class structure — the advisor's core point). NN-purity: I=100%, Y=71%.
- **MATRIX (issue 5) — STYLE IS THE HIDDEN VARIABLE, exactly as the advisor predicted:** per-clip min-DTW
  to every enrolled class: **Y:normal/high/loud -> I (18.6-24.0) · Y:low/quiet/slow -> O (19.9-22.8) ·
  Y:fast -> A (21.1)**. Y's 2-medoid split [high,loud,normal]|[fast,low,quiet,slow] (sil 0.315) aligns.
  Energetic Y = the /aɪ/ dominates -> I; reduced/slow Y = centralized -> O; fast Y = compressed -> A.
  (Also reproduces the live I:slow->W miss offline: I:slow nearest W 18.4.)
- **GOLDEN SURVEY (advisor's 5 questions; pooled-euclid proxy VALIDATED corr 0.884 vs DTW):**
  (1) **multimodality is UNIVERSAL** — every vowel shows 2-split substructure (sil: A .32, E .26, I .28,
  O .17, U .26); Y is NOT special for being multimodal. (2) ~2 diffuse modes/letter, weakly separated.
  (3) style-alignment of splits is CLEAN only for Y (and partially A: reduced styles split off); vowel
  splits are style-mixed = rendition/session variance. (4) pair overlap: **A<->E, A<->U, U<->diffuse**
  (purity A 81%, U 86%); I, O tight (95%). (5) **overlap pairs are STABLE across sessions** (A<->U + A<->E
  recur in r6 AND r7) = structural, not session noise.
- **REFRAMED CONCLUSION (sharper than "Y is multimodal"):** every letter has rendition modes; healthy
  letters' modes stay INSIDE their own class territory (vowel purity 81-95%). **Y's problem is that its
  modes each land in a DIFFERENT class's territory** (I/O/A by style). So V2 needs a representation in
  which Y's modes hang together (or per-mode prototypes that claim that territory) — judged full-pool.
- **NEXT-EXPERIMENT ORDER REVISED (evidence + industry-aligned, see
  [baby_ai_asr_landscape_lessons.md](baby_ai_asr_landscape_lessons.md)):** V2-feat **set #2 = raw LOG-MEL
  (26-band) + same DTW** — Q4 showed Y/I info concentrates in C7-C10 (fine spectral detail that MFCC's
  DCT truncation compresses); log-mel is the pre-DCT superset AND the industry input (USM/Chirp). Set #3 =
  formant/LPC trajectories. Both need the FULL-SET raw dataset (a e i o u w + y), 2 sessions (leakage-free
  held-out), captured via `run_benchmark.ps1 --save-raw` (Rule 15).

## V2 DIAGNOSTICS #4 — COEFFICIENT SWEEP: the log-mel hypothesis TESTED and (2-way) NOT SUPPORTED
## (2026-07-04, `.tmp/v2_coeff_sweep.py`; advisor's "isolate WHICH part of MFCC fails" — vindicated)
Replica of the frozen front-end validated bit-exact (max|diff|=0.0 vs extract_features), then ONLY the
spectral coding varied (framing/peak-norm/deltas/C0-drop analog/DTW held fixed), Y/I 2-way LOO:
- **MFCC K=13 (frozen) 85.7% · K=20 85.7% · K=26 (ALL DCT rows) 85.7% · LOG-MEL 26-band no-DCT: DTW 71.4%
  (WORSE), mean-pool 85.7%.**
- **Reading:** (1) "too few coefficients" NOT supported — C13-C25 add nothing; the kept 12 already carry
  what this distinction needs (consistent with Q4's C7-C10, which are INSIDE the kept set). (2) "DCT is
  the culprit" NOT supported — K=26 is a full-rank recoding of log-mel and ties. (3) **log-mel+DTW is
  WORSE because dropping the DCT removes the C0-DROP mechanism — overall level/energy re-enters spread
  across all 26 bands = the C0 lesson re-manifesting in distributed form** (mean-pool partially averages
  it out -> back to 85.7%). (4) The 2 persistent misses (y_fast margin12 0.0, y_slow 0.0 vs W/O ties) are
  GENUINELY AMBIGUOUS captures — every spectral-envelope recoding ties at 85.7% -> **that looks like this
  session's 2-way ceiling for ANY frame-spectral coding + Euclidean metric.**
- **=> L1's "log-mel rescues Y" DEMOTED** (2-way evidence against; full-pool test would need per-band
  level normalization to even be fair). **The strongest surviving V2 hypothesis is now MODE-AWARE
  MULTI-PROTOTYPE** (per-style-mode prototypes + Y enrolled = territory ownership), with formant/LPC
  trajectories as the representation candidate for the remaining ambiguous captures.
- **RANKS (ambiguity, not just winners):** Y wrongs are DEEPLY ambiguous — Y:fast A/W/I within 0.5 of each
  other (margin12 0.0), Y:slow O=W 22.8 (0.0), Y:low O vs W 0.7. I clips healthy (margins 2.2-6.9) except
  I:slow->W 1.3. **W is the runner-up for nearly every I clip** (watch: W is I's consistent 2nd).
- **BOOT (advisor):** Y's 2-medoid split reproduces only **3/7** under LOO -> the exact cluster PARTITION is
  UNSTABLE at n=7; the robust evidence is the style->class projection matrix (I/O/A by style), NOT the
  medoid split. Honesty carried into the multimodality claims.
- **PCA (exploratory, 77% var):** raw I clusters near enrolled i; raw Y scatters wide with NO home region;
  o/u/w occupy the lower-left band adjacent to reduced-Y. Consistent with the matrix; not proof.
- **REJECT TRADE measured (Q4): golden TRUE-POSITIVE accepted distances max=22.8 but only 1/100 in [19,25]**
  -> tightening reject 25->~20 costs ~1% deterministic TPs while bouncing 2 of 3 reduced-Y O-steals (20.7,
  22.8) — much cheaper than assumed. BUT live faint TPs (F004 zone) run 19.3+ -> Rule 10 forbids bouncing
  faint speakers; the product answer is the EXISTING 3-state UNCERTAIN confirm-flow widened to ~[20,25]
  (UX cost, not misclassification), plus Y ENROLLMENT (ownership) as the real fix. No production change
  made (Rule 13; this is analysis only).
- **PROTOTYPE-COUNT DISCOVERY (advisor principle, adopted into the plan):** never hardcode "Y needs K
  prototypes" — the engine should DISCOVER per-token mode count from data (cluster-validity on that
  token's captures, e.g. silhouette-gated 1/2/3-medoid), then allocate prototypes per mode. Scales to 26
  letters; aligns with G5 bounded plasticity.

## V2 DIAGNOSTICS #5 — Y IS A CONTINUOUS MANIFOLD, NOT DISCRETE MODES + the neighborhood graph
## (2026-07-04, `.tmp/v2_manifold_graph.py`, advisor-directed; changes the V2 recommendation AGAIN — correctly)
- **(A) MANIFOLD TEST:** per Y clip, position on the I<->O axis t = minDTW(->I) − minDTW(->O), vs physical
  covariates. **Sorted t spreads EVENLY -14.2..+12.4 (largest-gap/spread = 0.26 -> CONTINUOUS, no dominant
  gap); spearman(t, duration) = −0.86 = SIGNIFICANT even at n=7** (peak −0.71 directional, F0 −0.11 nil —
  pitch-insensitivity is expected of the MFCC envelope). **Physical reading (advisor-softened, 2026-07-04):
  the dominant latent variable appears CORRELATED with articulation duration/energy.** "Articulation
  completeness" (fuller /aɪ/ glide -> I-side; truncated/reduced -> rounded onset dominates -> O-side) is
  the leading INTERPRETATION, not proven: duration/trim/energy/DTW form a COUPLED system — dur here is
  POST-TRIM duration (faint captures trim to the loud core -> dur/peak entangled); loud/high gained-peaks
  clipped at 1.0; n=7, one session.
- **CONSEQUENCE: "mode-aware multi-prototype" framing CORRECTED.** Y's variation is not k discrete modes to
  discover — it is a 1-D-ish continuum. Discrete prototypes remain a PIECEWISE APPROXIMATION of a manifold
  (min-DTW over enough points along the continuum still works pragmatically), but the discovery question is
  now "is this token's variability manifold-like or modal?" per token, BEFORE choosing the model family.
  Manifold-like favors interpolation/trajectory-aware matching/metric learning; modal favors prototypes.
- **CORE PRINCIPLE ELEVATED (advisor, adopted verbatim): "Don't optimize for a fixed number of prototypes.
  Optimize for discovering the SIMPLEST REPRESENTATION that explains the observed variability."** Covers
  1 prototype, k prototypes, or a continuous manifold — evidence decides, never assumption.
- **(B) NEIGHBORHOOD GRAPH** (golden a/e/i/o/u ×21 + enrolled W templates ×7 + raw Y ×7, pooled proxy):
  diagonals A 75 / E 87 / I 87 / O 97 / U 79 / W 57 / **Y 29%** (Y's neighbor slots go 62% to I — Y has no
  home). **Cross-edges >=10%: W->U 33% and Y->I 62% — the metric DISCOVERED the phonetic communities**
  ({W,U} via the /uː/ name-ending; {Y,I} via /aɪ/) with zero phonetics told to it. A->E 10% / A->U 10% =
  the known boundary pairs, again.
- **ADVISOR CLAIM CORRECTED (Rule 11 verify-before-accept): "W and I share /aɪ/ at the end" is phonetically
  wrong — W = /ˈdʌbəl.juː/ ends in /uː/ (graph agrees: W->U 33%, W->I 0%).** The "W runner-up to I clips"
  from RANKS is a NEW-SESSION phenomenon (raw I clips vs enrolled W), NOT present in golden I clips (I->W
  0% in the graph) -> session-drift watch item, not a stable neighborhood. Plausible link if it recurs:
  the [j] glide in /juː/ is the semivowel of /i/ — speculative, needs session 2.
- **PRE-REGISTERED PREDICTION (advisor, 2026-07-04, falsifiable — test when the formant experiment runs):
  formants may help reduced-Y (spectral), but will NOT fix fast-Y (trajectory compression in TIME, not
  spectral ambiguity).** If wrong -> spectral story wins; if right -> Y contains MULTIPLE failure
  mechanisms. The manifold result (duration axis) already leans this way. Record the outcome either way.

## V2 DIAGNOSTICS #6 — SAMPLING DENSITY vs DECISION BOUNDARY (2026-07-04, `.tmp/v2_manifold_density.py`)
## + the CENTRAL V2 RESEARCH QUESTION (advisor reframe, adopted)
- **Method:** Y clips ordered along t; consecutive DTW spacing s_i vs rival distance r_k (nearest enrolled
  class). Manifold-local coverage criterion: a query between two samples is ~s_i/2 from its nearest Y
  sample -> claimed by Y iff s_i/2 < min(r_i, r_{i+1}).
- **RESULT: spacing roughly UNIFORM (mean 19.8, CV 0.19) and coverage 6/6** — every adjacent gap satisfies
  s/2 (6.7-12.3) < rival (18.6-24.0). **Prototype placement therefore reduces to a SAMPLING-DENSITY
  problem** (advisor's formulation vindicated): at this density, 7 samples along the continuum would claim
  Y's own region.
- **THE HONEST OTHER HALF — coverage is ONE-SIDED.** The Phase-1 JOINT GATE already showed enrolling Y with
  exactly this kind of 7-style set STEALS 8 golden I clips (F010/F015). Coverage (Y-recall) and
  INTERFERENCE (I-precision) are different constraints: Y's manifold passes THROUGH I's territory
  (Y:normal->I 18.6 = rival IS I). The full geometric criterion is TWO-SIDED: s/2 < rival AND every rival
  class's own samples stay closer to their templates than to Y's. Density fixes the first; only a
  REPRESENTATION (or decision-level margin/context) can fix the second.
- **CENTRAL V2 RESEARCH QUESTION (adopted as the frame for all V2 work, advisor 2026-07-04):**
  **letters are CONTINUOUS ACOUSTIC MANIFOLDS -> decision regions.** Per token ask: (1) is its variability
  manifold-like or modal? (2) what is the simplest representation that explains it? (3) how densely must it
  be sampled so interpolation error stays below the decision boundary — BOTH sides (own coverage + rival
  non-interference)? Algorithm choice (DTW / prototypes / embedding / NN) FOLLOWS from those answers,
  never precedes them. This frame also explains V1 cleanly: vowels = compact regions (single-per-style
  sampling sufficed); Y = a manifold stretching across neighbors' territories.
- **Matcher statement kept NARROW (advisor point 7): "on the current Y/I dataset, changing the matcher did
  not outperform changing the representation." Bursts (B/P/D/T/K/G) may behave differently — the predicted
  test: the DTW==mean-pool equality should BREAK on burst-cued letters (localized cue), a cheap probe when
  E-set raw data exists.**
- Caveats: s/2 is a manifold-LOCAL bound; rivals measured against the CURRENT 6-letter pool (rival
  distances SHRINK as vocabulary grows -> coverage margins tighten with every adopted letter); n=7,
  single session (F008).

## V2 FULL-SET CAPTURE SESSION 1 of the 7-letter set (2026-07-04, benchmark-20260704-105511) —
## 49 raw clips banked; "very poor 67.3%" DECOMPOSED (engine unbroken); style-keyed prototypes KILLED
- **Dataset: 49/49 raw clips saved** (a e i o u w y × 7 styles) -> `eval/v2_raw/`. Y/I now have TWO
  sessions (000150 + 105511) -> leakage-free held-out analysis for Y/I is UNLOCKED. a/e/o/u/w have one
  session (second still needed for their held-out).
- **Headline 33/49 = 67.3% decomposed:** Y 0/7 by design (not enrolled) -> in-vocab 33/42 = 78.6%.
  **Golden run immediately after on the same living DB: 100/105, GATE PASS, 0 regressions -> the engine
  and memory are UNBROKEN; the drop is session-level.** 7/9 in-vocab misses are margin <=0.6 coin-flips on
  the documented boundaries (A<->E, U<->O/A/W); 1 confident-wrong (E:low->W:high, margin 5.5). Session
  energy ran ~half the prior session (peak median 0.347 vs 0.651) -> centralization -> boundary flips
  (F004 mechanism; the continual-learning loop is the designed absorber, Rule 10).
- **DECISIVE NEGATIVE RESULT: Y's style->class mapping did NOT reproduce across sessions** (only
  high/loud->I stable; normal I->A, quiet O->I, fast A->O, slow O->A, low O->A). Style labels are NOT
  stable anchors — a clip's manifold position moves with the session's articulation energy/duration.
  **=> style-KEYED prototypes are a dead design. What must be sampled is the MANIFOLD (by position), not
  the style label.** Manifold model strengthened; the advisor's reproducibility concern was correct.
- W-as-I's-runner-up: partially reproduced (4/7 I trials live; still 0% in golden) -> live-session
  phenomenon, keep watching in session 2.

## V2 DIAGNOSTICS #7 — HELD-OUT CROSS-SESSION Y/I (2026-07-04, `.tmp/v2_heldout_yi.py`, s1=000150 vs
## s2=105511): DTW RE-VINDICATED; mean-pool COLLAPSES; Y enrollment nearly gate-viable
- **(A) The DTW==mean-pool equality was a SAME-SESSION ARTIFACT — the advisor's caution was exactly right.**
  Held-out 2-way 1-NN: train-s1->test-s2 **DTW 92.9% vs mean-pool 42.9% (below chance!)**; s2->s1 DTW
  85.7% vs pool 64.3%. Within a session, similar pace/duration lets time-averaging work; across sessions
  durations vary wildly (0.20-0.78s) and pooling smears differently -> collapse. **TEMPORAL ALIGNMENT IS
  ESSENTIAL cross-session. "Changing the matcher did not outperform changing the representation" stands
  ONLY same-session; the trajectory (which DTW preserves) carries real information across sessions.**
  (The advisor's hypothetical "another day could produce pool 70 / DTW 86" happened almost verbatim.)
- **(B) ENROLL-SIM (s1's 7 raw Y clips as Y templates on the living pool): Y recall 5/7 on s2** (misses
  Y:high->I m0.5, Y:quiet->I m0.8 — both with Y 2nd, razor-thin), **I safety 6/7** (I:normal->A = the same
  A-drain miss as the live benchmark; Y stole NOTHING from I), **GOLDEN interference: 1/100 steals**
  (r7_i_normal 17.6 -> Y 13.0) — **vs 8 steals when Y was enrolled in Phase 1.** The two-sided boundary
  criterion (coverage + non-interference) is NEARLY satisfied by plain min-DTW with manifold-sampled raw
  templates. CAVEATS: s1/s2 are same-DAY sessions (~11h apart; voice-state correlated) though the golden
  steal test IS cross-day (June clips vs July Y); steal reference = baseline dists from the FROZEN db while
  the sim pool = living db (learned I templates likely defend I better -> may understate steals slightly);
  raw clips used as templates without enrollment quality-selection; ONE session pair (F008).
- **(C) MANIFOLD REPLICATES directionally on s2:** largest-gap/spread 0.39 (continuous-ish), spearman(t,
  duration) = **-0.75** (s1: -0.86), peak -0.54 (s1: -0.71). And the anchor is DURATION, not style, again:
  s2's most-I-side Y is Y:high (dur 0.78s) while s1's was Y:normal — style flips, duration logic holds.
- **REVISED PICTURE:** (1) V2 must treat representation AND temporal structure as a package — pooled/static
  codings are dead for cross-session use; (2) **Y on the V1 engine is closer to adoptable than the Phase-1
  gate suggested** — the fair next test is a REAL staged Y enrollment (manifold-spanning samples via
  run_train --db staging) -> real joint gate (eval_golden + benchmark), on a DIFFERENT day; (3) the strict
  0-regression gate would still BLOCK on the 1 steal -> decision options if it recurs: defensive I
  coverage (continual learning) or UNCERTAIN-band handling for the stolen region.

## FORMANT (SOURCE-FILTER) PROBE — first EVIDENCE that a physics representation beats MFCC on Y/I
## (2026-07-05, `.tmp/formant_probe_yi.py`, user's "make a small test" — leakage-free, 2 sessions, n=14+14)
Same raw Y/I audio, two representations, cross-session (train one session, test the other):
| representation | silhouette(Y\|I) | cross-session 1-NN (s1->s2 / s2->s1) |
|---|---|---|
| MFCC mean-pool 24d (current) | **+0.042** | 57% / 43% (≈ chance) |
| FORMANT F1/F2/F3 + F2-onset + F2-slope (LPC, pure numpy) | **+0.150** | **71% / 79%** |
- **~3.5x better class separation and ~chance->75% held-out.** The physical cue (lip-rounded /w/ onset =
  low F2 rising sharply, captured by F2-onset + slope) carries the Y/I distinction that whole-clip MFCC
  statistics largely discard. First measured support for "represent the vocal-tract resonances, not the
  generic spectrum." CAVEATS: n=28, ONE speaker, 2-way (F008 vacuum still applies to absolutes; the
  COMPARISON is the result); LPC formants are noisy; not yet full-pool. NOT production — evidence for the
  V2 representation track only. Pre-registered prediction (fast-Y vs reduced-Y split) still to be tested.
- **=> V2 representation direction = SOURCE-FILTER / ARTICULATORY features (formants/resonances/onset
  trajectory), judged on the frozen golden+hardset harness, before any neural. This probe is step 1 and
  it cleared the bar.**

## Immediate next step (on user go)
1. Freeze + document V1 (A E I O U W) as the checkpoint. [done in CLAUDE.md]
2. Capture the V2 raw dataset via `run_benchmark.ps1 --save-raw eval/v2_raw <letters>` (the BENCHMARK
   format + raw-audio sink; NO new script/format — Rule 15). Start with Y vs I; multiple sessions.
3. V2-feat experiment on Y/I: does handcrafted consonant-aware features separate them (LOO + joint golden)?
   -> if yes, expand + gate; if no, escalate to V2-nn. Report with 7-point + save (F-record either way).
