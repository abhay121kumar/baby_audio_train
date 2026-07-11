# FUNCTIONALS TRACK — RESULTS (2026-07-06)
Isolated (Box C). LOO on `baby_state_stage_jkh.db` = trained families (a e i o u w y) + NEW live-captured
untrained /eɪ/ glide family (j k h, train-20260706-082741: K,H locked 7/7; J 5/7 J:low→K J:slow→U/K). n=87
templates, 1 speaker, within-session LOO. Frozen recognizer + living DB never written.

## EXP-01 — R / min-vs-mean functional divergence (Option 2)  → CONFIRMED + GENERALIZES
| set | DTW-min 1NN | mean 1NN | argmin-min ≠ argmin-mean |
|---|---|---|---|
| ALL (87) | 79.3% | 65.5% | **33% (29/87)** |
| TRAINED a e i o u w y (66) | 81.8% | 66.7% | 30% |
| UNTRAINED j k h (21) | 71.4% | 61.9% | **43%** |

- **The divergence is GENERAL, not S/F-specific.** argmin-min ≠ argmin-mean in 33% of queries, spread across
  A, I, U, W, O, Y, J, K, H — far more than the pre-registered "≥3 families" bar. On the NEW untrained glide
  family it is even higher (43%).
- **Bidirectional (confirmed at scale):** `min-SAVES` (mean wrong, min right: a#2/4/5, i#17/19/50, u#53/54/64/65,
  y#43-46, k#76/78/79, h#83) AND `min-WRONG` (mean right, min wrong: a#6, i#48/49, w#59, o#60, y#57, j#71/72,
  k#74/75/77). Neither functional dominates → **no global "switch to mean"** (kills that tempting fix; matches
  the prior min>mean vowel result — DTW-min is still the better single functional, 79 vs 65).
- **Of the 18 min-errors: 6 would be fixed by mean (min/tail-caused), 12 both-wrong (genuine overlap).** So ~⅓
  of errors are decision-rule/tail artifacts, ~⅔ real representation overlap.
- **Continual-learning `learned`-role templates carry the most extreme R** (o#60 R=−33.95, i#49 R=−19.39) — the
  loop's boundary renditions are exactly where min and mean diverge hardest.
- **DECISION (pre-registered):** criterion MET → record as a **hedged METHODS FINDING**: *"analysis functionals
  (silhouette/μ/within-between = mean) and the production decision functional (argmin over templates = extreme
  order statistic) diverge on the SAME representation, generally across families; a conclusion from one does not
  transfer to the other."* NOT a law yet (within-session, 1 speaker → needs cross-session replication). **CAUSE
  NOT concluded** (placement vs tail-crossing vs multimodality) — R is a 2-moment summary; full object = left-tail
  CDF P(D<d). Never diagnose a min with a mean.

## EXP-02 — speed-invariant trajectory shape vs DTW (Option 3)  → REFUTED on its own metric
| set | DTW | arc-len (speed-removed) | SRVF-resampled |
|---|---|---|---|
| ALL (87) | 79.3% | 81.6% | 44.8% |
| TRAINED (66) | 81.8% | 81.8% | 42.4% |
| UNTRAINED jkh (21) | 71.4% | 81.0% | 52.4% |
| **SLOW style (10)** | **80.0%** | **70.0%** | 50.0% |
| FAST style (9) | 77.8% | 77.8% | 55.6% |

- **The pre-registered hypothesis was: a speed-invariant curve distance beats DTW on the fast/slow family.**
  Result: **on SLOW clips arc-len is WORSE than DTW (70% vs 80%)** — the opposite. REFUTED.
- Overall arc-len +2.3pts and jkh +9.5pts look positive, but those are **2 clips each = within noise** (n=21).
  Not a real win. SRVF-resampled (no DP reparam) 44.8% = refuted as implemented.
- **Insight (why it fails):** DTW already has PARTIAL time-warp invariance and that captures most of the speed
  benefit; removing ALL speed (arc-length) OVER-normalizes and HURTS slow clips because duration/rate carries
  real identity (consistent with exp04's "rate-invariance is a sweet spot, not a full removal"). The trajectory
  matters — but DTW is already a competitive trajectory method; full speed-removal is too much.
- **DECISION (pre-registered):** cheap Level-1 trajectory proxy REFUTED. Level-2 (estimate the generating flow
  ẋ=F(x)) is untested and likely ILL-POSED at n=7 renditions/token → not attempted. Trajectory track DOWNGRADED.
  Honest scope: this refutes the cheap SHAPE proxy, not the deep dynamical-system idea (which we can't yet test).

## EXP-03 — DYNAMICAL LAW (compare the generating law, not the points)  → REJECTED (as hard as SRVF)
Model each utterance as a linear flow `x_{t+1} ≈ A x_t` in a shared 5-D Koopman/DMD space; invariant = spectrum
of A (+ dimensionless damping ratios built for rate-invariance). This is the FIRST test that compares the LAW,
not sampled points. Held to the user's falsification bar (stable across rate/loud/session AND discriminative,
esp. where distance disagrees).

**Within-session LOO (exp03, jkh DB, n=87):**
| metric | ALL | J/K wall | rate-stability (fast~slow vs fast~other) |
|---|---|---|---|
| DTW (points) | 79.3% | 64% | — |
| dyn-law raw | 14.9% (≈chance) | 21% | ratio 1.15 = NOT invariant |
| dyn-law dimensionless | 16.1% (≈chance) | 14% | ratio 1.07 = NOT invariant |
- Fixes only 3/18 DTW errors (noise). **MEANING: dominant |λ| ≈ 0.95–1.00 for EVERY letter** (A .976, E .993,
  I .951, O 1.003, U .980, Y .954, J .991, K .963, H .970, W .970) → the *dynamics are generic*; letter identity
  is NOT in "how it moves."

**Cross-session (exp03b, eval/v2_raw, train Jul-4 / test Jul-5, 7 letters, chance 14.3%):**
- DTW(points) = **59.2%** ; LAW(DMD spectrum) = **24.5%** (barely above chance).
- Y/I wall (2-way, chance 50%, n=14): DTW **79%**, LAW **79%** — law TIES on the binary but never BEATS; on full
  multiclass it collapses to chance. Not evidence for dynamics.
- session-stability ratio 0.83 (weak; NOT invariant by <0.7 bar). Note: the DMD eigenvalues are MORE sensitive to
  RATE than to session (fast/slow scales the flow) → they fail the very rate-invariance the hypothesis needs.

**VERDICT (narrowed to EXACTLY what was falsified — user-corrected 2026-07-06):**
Falsified: *"identity is captured by the spectrum of a single LINEAR AUTONOMOUS generating operator (Koopman/DMD)."*
On our data that invariant is near-chance multi-class (24.5% cross-session vs DTW 59.2%) and not rate/session-
stable. Positional trajectory information (DTW) is substantially more discriminative than THIS linear dynamical
abstraction on our dataset (1 speaker). **That is all.**

**Three logical over-reaches I made and RETRACT (same error-form as silhouette→placement):**
1. Only `ẋ=Ax` (linear, autonomous, single-operator) was tested. Speech is `ẋ=F(x,u(t))` (nonlinear, FORCED,
   switching). **H1 nonlinear / H2 forced-controlled / H3 hybrid-phase-transition remain UNTESTED, not refuted.**
   Earned statement = "one linear operator's spectrum is generic (|λ|≈1)", NOT "dynamics are generic."
2. **"Identity in targets NOT the law" is a FALSE DICHOTOMY.** The target is an ATTRACTOR of the dynamics
   (x(t)→x_f, x_f produced by F). DTW beat the eigenvalue SPECTRUM specifically (which discards attractor
   LOCATION); a dynamical description retaining fixed points would retain the target. Position ⟂ dynamics is wrong
   — they are entangled.
3. **"Strip position, keep the law" is imprecise.** A is estimated FROM positions; eigvals(A) is a lossy
   COMPRESSION of positional info, not its removal. Finding = this compression is less discriminative than the
   raw trajectory.

**Convergent falsifiable lead (from exp02+exp03 + the forced/hybrid correction):** a SEGMENT/REGIME-structured
model (onset/nucleus/coda as modes) is the *testable* form of "nonlinear/forced/hybrid dynamics" — and it is also
where the onset/segment-positional lead points, and what HMMs formalized. Must be TESTED, not assumed. Global-
distance variants (exp02) and the single-linear-operator law (exp03) are eliminated with evidence; everything
richer is OPEN.

## EXP-04 — SEGMENT/REGIME localization (the surviving lead)  → the WALL DECOMPOSES (1/3 predicted)
2-way LOO 1-NN, DTW restricted to proportional regimes (rate-normalized) vs whole-clip. Pre-registered: onset
for J/K + Y/I, coda for S/F; supported only if the predicted regime beats whole-clip on ≥2/3 families.
| family | whole | onset20 | onset33 | nucleus | coda | predicted | outcome |
|---|---|---|---|---|---|---|---|
| Y/I | 70.0% | 80.0% | **85.0%** | 75.0% | 65.0% | onset | ✅ onset wins **+15pts (+3 clips)** |
| J/K | **78.6%** | 71.4% | 71.4% | 71.4% | 64.3% | onset | ❌ whole best, no regime helps |
| S/F | **92.9%** | 71.4% | 71.4% | **92.9%** | 85.7% | coda | ❌ whole/nucleus best |

**VERDICT (pre-registered): the GENERAL hypothesis is NOT supported (only 1/3).** But it is not a flat negative —
**"the wall" is three different problems:**
- **Y/I → onset-localized cue CONFIRMED** (restricting to the first third lifts 70→85%; coda worst 65% — both end
  in /ɪ/). Matches F015 (cue at 0–20%). **Concrete lever: onset-weighted positional matching for the /aɪ/ pair.**
- **S/F → NOT a representation wall at all.** 2-way LOO is **92.9%** (S and F *are* separable in isolation). So the
  benchmark F→S collapse (F 1/7) is **multi-class prototype competition** (Option-1 / placement), not intrinsic
  overlap. Lever = decision/prototype management (the ~⅓ decision-layer errors from EXP-01), NOT new features.
- **J/K → the genuinely hard one.** Neither 2-way-easy (78.6%) nor regime-localized (no regime beats whole). The
  dʒ/k onset difference is not isolated at 1/3 granularity → needs finer onset analysis or a different feature;
  no cheap lever found.

**Meaning:** we stopped treating "the wall" as one phenomenon. It's (a) onset-localized (Y/I → onset weighting),
(b) decision/placement (S/F → Option-1 lever, info already present), (c) genuinely hard (J/K). n=14–20, 1 speaker
→ directional. This is the surviving lead, now scoped to exactly where it applies (Y/I), not oversold.

## EXP-05 — Hyp A (coverage) vs Hyp B/C (representation/readout), via F(d)=P(D<d). NO new data.
Two data-free proofs per wall pair: (1) AUC=P(D_within<D_between) = representation separability of the DISTANCE
distribution (decision-rule-independent; 0.5=blind); (2) subsample learning curve acc(k prototypes/class) =
marginal value of coverage on EXISTING clips (rising=coverage helps; flat=won't).
| pair | AUC (bulk) | learning curve acc(k) | top slope | verdict |
|---|---|---|---|---|
| S/F | 0.555 | 57→69→76→81→88→**94%** | **+5.9 rising** | **A coverage-limited** (loop-fixable, not big-data) |
| J/K | 0.612 | 64→74→80→80→82→83% | +1.5 saturating | partial (coverage→~83%, residual representation) |
| Y/I | 0.619 | 60→66→69→71→73→74→73→**72%** | **−0.9 plateaued** | **C readout-limited** (whole-clip caps ~74%; onset=85%) |

**KEY: bulk distance is BLIND for all three (AUC 0.56–0.62 ≈ coin).** The mean carries ~nothing; recognition
rides ENTIRELY on the LEFT TAIL (min). Confirms F(d)'s left tail as the governing object (user's proposed lens).
**A-vs-B discriminator = the learning-curve SHAPE, not AUC** (my exp05 auto-label keyed on AUC alone and wrongly
tagged all three "B" — corrected here).

**CONCLUSION (retracts "data is binding"):** NOT uniformly data. S/F = coverage-limited (the loop's job — a few
renditions, not 3M-sample training). Y/I = readout-limited (more data won't move whole-clip past ~74%; the fix is
a MATH/metric change — onset weighting extracts info already present). J/K = partial (coverage to ~83%, residual
representation). → The map tells us WHERE a new math/physical representation is genuinely required (Y/I, J/K) vs
where the existing engine+loop suffices (S/F). Caveat: n=14–20, 1 speaker, subsample curves = directional.

## EXP-06 — the ORDER-STATISTICS theory CONFIRMED (user's framework) → see THEORY_left_tail_envelope.md
Tested: does acc(k) = 1-(1-F)^n (left-tail extreme-value amplification) predict the coverage curves from the raw
distance CDFs alone? YES: MAE S/F 3.2, J/K 2.8, Y/I 4.7 (overall 3.6 pts) — representation enters ONLY via F's
shape. Lower-envelope confirmed: only ~2 of 13-19 prototypes active per decision. The iid model MISSES Y/I
(plateaus 74% vs predicted 84%) → prototype CORRELATION (effective coverage < n) is the next term. A/B/C collapse
into ONE object: the lower envelope of the left-tail distance distribution + effective independent coverage.
Improvement levers act on F: (L1) fill within-tail with INDEPENDENT renditions (loop), (L2) push between-tail
RIGHT via representation/metric (onset weighting; new physical feature) = the math/physics lane. Not big data.

## EXP-08 — toward the GENERATOR LAW F(d|theta) + L2 mechanism (both confirm the two-level theory)
**EXP-08a (generator-law probe, golden vowels):** does a physical parameter theta lawfully deform F's left tail?
Nearest same-letter distance by style: fast 10.4 (tightest) → normal 11.1 → slow 11.8 → low 12.1 (edge).
Cross-letter CONSISTENCY (avg-rank, std): **fast (2.0, std 1.26) and slow (4.8, std 1.17) are the two most
consistent** — fast always tightest, slow always at the manifold edge, EVERY letter. loudness/pitch scatter
(std 1.9-2.3, letter-specific). ⇒ **SPEAKING RATE is a real, cross-letter-lawful control on F's left tail**
(slow→edge = the recurring slow-style failures across the whole project). First empirical handle on F(d|theta).
Magnitude modest (~15% range); the low-variance ordering is the signal. n=15/style, 1 speaker.

**EXP-08b (L2 mechanism, Y/I):** does onset-weighting improve by DEFORMING F? YES, exactly as predicted:
| quantity | whole | onset(1/3) | delta |
|---|---|---|---|
| F_within p10 | 15.75 | 13.10 | −2.65 (own pulled left) |
| F_between p10 | 18.87 | 20.17 | +1.30 (rivals pushed right) |
| mean min-between | 18.42 | 21.41 | **+3.00** |
| mean min-within | 14.26 | 12.12 | −2.14 |
| margin (B−W) | 4.16 | 9.29 | **+5.13 (doubled)** |
| 2-way acc | 0.70 | 0.85 | +0.15 |
Onset pushes F_between's left tail RIGHT (+3.0) MORE than it moves F_within (−2.1). **L2 CONFIRMED: a
representation change == an F-deformation.** ⇒ coverage and representation are UNIFIED — the same operation on F
from opposite sides (coverage fills F_within's left tail; representation pushes F_between's right). The theory's
first successful prediction. n=20, 1 speaker, onset=proportional 1/3 (crude).

## EXP-09/10 — invariant + persistence (vertical deepening, user-directed)
**EXP-09 (is there an invariant under rate?):** rate acts as a clean AFFINE symmetry: slow ≈ 1.32·fast − 3.3
(R²=0.992); affine removes 75% of the fast↔slow gap (KS 0.217→0.053). BUT the standardized SHAPE is generic
(within-vs-between null KS 0.051 ≤ rate-collapse 0.083) → the shape is NOT identity-bearing. **Resolution: identity
is the class-conditional LEFT-TAIL LOCATION (within median ~16 vs between ~27), and rate is an affine GAUGE on it.**
No hidden conserved scalar above the distribution — the location IS it. NEW NO-DATA LEVER: rate-normalize distances
(divide α, subtract β for a rate-estimated query) to remove the slow→edge penalty mathematically (targets the
project's oldest failure = slow-style; untested hypothesis).

**EXP-10 (envelope persistence vs instantaneous):** corr(instantaneous winner-share, persistence)=0.85 all families.
Hidden-critical prototypes (never win in full set, win under perturbation) EXIST but rare: 1 of 48 (a J/K proto);
truly-dead 3 of 48. → persistence is the CORRECT keep/drop criterion (catches hidden-critical, confidently prunes
dead); instantaneous is a decent proxy now; hidden-criticality GROWS with prototype count → matters at product scale.

**Synthesis (conserved structure):** identity = class-conditional left-tail location; the structurally-essential
prototypes are those whose envelope-membership PERSISTS under both prototype perturbation (Q2) and the rate affine
gauge (Q1). Continual-learning rule, deepened: keep GAUGE-INVARIANT ENVELOPE MEMBERS (on the envelope AND robust
to the rate transform), not current winners. Readout law qualified: it holds FOR finite-prototype NN recognition.
Caveat: n=15-20, 1 speaker, directional.

## EXP-11 — rate-normalized distances (first IMPROVEMENT attempt from the theory) → clean NEGATIVE
Golden LOO n=105. baseline 96.2%. Per-template-rate bias (fast −1.17 / normal +0.10 / slow +0.69) = the EXP-08a
edge effect, real. BUT: (a) per-QUERY affine correction = 96.2% EXACTLY (argmin-invariance CONFIRMED — a monotone
per-query rescale cannot change classification); (b) per-TEMPLATE-rate correction 96.2%→95.2% (fixed 0, regr 1,
slow-queries 100%→100%). => rate-normalization does NOT improve recognition.
**Meaning:** the rate gauge (EXP-09) is real but CLASSIFICATION-INERT. Identity = the RAW left-tail location.
**SHARP PRINCIPLE (the useful output):** only ASYMMETRIC, CLASS-SEPARATING deformations of F improve recognition,
NOT distance rescalings. onset-weighting HELPED (EXP-08b: F_between +3.0 vs F_within −2.1, argmin changed, +15pts);
rate-normalization DIDN'T (monotone/near-symmetric, argmin unchanged). => any future physical feature must be
CLASS-DISCRIMINATIVE (push rival vs own tails by DIFFERENT amounts), not merely nuisance-normalizing. Design law.

## EXP-12/13 — GENERATOR-LAW extension: find the class-discriminative axis + first IMPROVEMENT
EXP-12 (weighted-DTW over physical spectral axes: tilt C1-2 / fine C7-12 / static / delta), 2-way LOO per pair:
- J/K: **flat 85.7% across EVERY axis** → no MFCC-dim reweighting helps. J/K's discriminator = VOICING (J voiced /dʒ/
  vs K voiceless /k/), which the C0-dropped MFCC discards (source periodicity). MISSING physical axis; needs raw audio.
- S/F: saturated 92.9% (2-way easy); `fine` best AUC (0.592), `tilt` HURTS (78.6%). Physics-consistent (frication=fine
  structure) but no headroom — S/F's real problem is placement (EXP-05).
- Y/I: `fine`/`delta` +5pts (75%), `tilt` HURTS (65%). But smaller than the TIME lever.
- Cross-cutting: spectral-dim reweighting is a WEAK lever (<=+1 clip); `tilt`(low-order) anti-discriminative everywhere.

EXP-13 (stack what helped, Y/I): **onset-crop(1/3) = 90% vs whole 70% (+20pts); fine adds NOTHING on top of onset
(90% either way).** => For Y/I the discriminative axis is TIME (onset transition), and it SUBSUMES the spectral lever.
**FIRST REAL IMPROVEMENT: onset-cropped DTW for the /aɪ/ pair, +15-20pts** (85% frozen-matcher / 90% here). Satisfies
the EXP-11 design law (class-discriminative deformation: drops shared nucleus, pushes F_between right).

**Generator-law map:** Y/I = time(onset) [IMPROVABLE now]; S/F = fine/frication [no 2-way headroom, placement];
J/K = VOICING [missing from features -> needs raw-audio voicing/harmonicity, the precisely-named next physical axis].
Caveat: n=14-20, 1 speaker, my weighted-DTW is squared-cost/tie-handling (dir + magnitude robust; absolute % offset).

## EXP-14 — CROSS-SESSION validation RETRACTS the onset "improvement" (rigor caught a leaky win)
A) v2_raw Y/I cross-session (train Jul-4 / test Jul-5, leakage-free): **whole 86% (12/14), onset(1/3) 71% (10/14)
   — onset HURTS cross-session.** The EXP-04/12/13 onset win (70→90%) was a WITHIN-SESSION/DB artifact (same-session
   onsets cluster). RETRACTED as an improvement.
B) vowel safety: A/E whole 100%→onset 95%, U/O 100%→100% (onset mildly hurts sustained vowels; moot now).
**WHY:** the onset IS where the Y/I cue lives, but it is also the MOST SESSION-VARIABLE region; cropping keeps the
discriminative-but-volatile part and drops the session-stable rest → wins within-session, loses across sessions.
Whole-clip averages in stable material → generalizes (86%).
**NEW DESIGN LAW (sharpens EXP-11):** a usable deformation must push F_between right CROSS-SESSION, not just within.
Discriminative ≠ usable; discriminative AND session-invariant = usable. => Y/I needs a SESSION-INVARIANT onset
feature (not a crop); S/F = placement; J/K voicing = the only un-refuted candidate (needs raw audio to test).
Status: NO usable improvement found yet — but a true negative, not a leaky positive. n=14 test, directional.

## EXP-15 — session-invariant onset-nucleus CONTRAST → REFUTED (chance)
Cross-session Y/I: whole 86%, onset-crop 71%, onset−nucleus contrast **50% (chance)**. The physical claim holds
(Y contrast 28.9 > I 24.2) but the mean-difference vector loses the glide's temporal structure → cannot classify.
Second consecutive negative on the onset lever. **Whole-clip DTW remains the cross-session champion (Y/I 86%).**

## CONSOLIDATED — generator-law lever hunt on EXISTING features is EXHAUSTED (all refuted)
spectral-dim reweight = weak; onset-crop = cross-session refuted; onset-nucleus contrast = chance; whole-clip DTW
= champion. => stop hunting cleverer functions of the STORED features. One un-refuted physical hypothesis remains:
**VOICING for J/K** (not in the 24-dim MFCC; needs raw-audio harmonicity/autocorrelation). That requires a short
RAW capture of J/K (+S/F) with --save-raw (we only stored features). Computing voicing = pure math/physics, NO
training/big-data — but needs the raw waveforms. That is the next real experiment; everything testable on existing
data has been tried and honestly refuted.

## EXP-16 — VOICING beats MFCC on J/K (the first physical feature that works) — PROMISING, not yet confirmed
Raw J/K (14 clips, 1 session). Voicing = autocorr-peak periodicity (pure DSP, no training).
- voicing RISE (nucleus−onset periodicity): J=−0.029 (voiced throughout), K=+0.030 (voiceless→voiced), AUC(J>K)=0.14
  (K>J ~86%) — exactly the phonetics.
- onset voicing J 0.67 > K 0.63 (AUC 0.65); onset ZCR K 0.070 > J 0.051 (AUC 0.33) — both right direction.
- **voicing-only 1-NN LOO = 11/14 (79%) vs MFCC-DTW 8/14 (57%): +22 pts on the hardest wall.**
Why it matters: (1) a NEW physical variable MFCC provably lacked (EXP-12 flat 85.7% across all reweightings —
voicing is in source periodicity C0-drop discards); (2) SESSION-INVARIANT BY CONSTRUCTION (within-utterance rise
contrast → session shifts cancel; the property onset-crop lacked → EXP-14); (3) pure DSP, no training.
GUARDRAILS: n=14, ONE session, +3 clips. "session-invariant by construction" must be TESTED not asserted
(EXP-14 lesson). => PROMISING, not confirmed. NEXT: (a) 2nd J/K session → cross-session confirm; (b) MFCC+voicing
FUSION under the golden/hardset gate (isolated) — does adding voicing to the decision beat MFCC alone with 0 regressions.

## EXP-17 — MFCC+voicing FUSION → voicing DOMINATES; the J/K wall is cracked (1 session)
Benchmark queries vs train templates (n=14): MFCC-only 50% (near chance), **voicing-only 86% (12/14)**, naive
z+z fusion 71% (WORSE — MFCC drags it), oracle 93% (complementary). => For J/K, voicing must DOMINATE the decision,
not be equal-weighted; a voicing-led fusion could reach ~90%+ (oracle 93%). A single physics feature (autocorr
periodicity) beats the whole MFCC representation on the wall MFCC couldn't touch (EXP-12 flat 85.7%).
**This is the track's breakthrough:** a physically-grounded, session-invariant-by-construction feature (voicing-rise)
cracks the hardest pair. Came from the failure loop (onset-crop refuted → within-utterance contrast → voicing).
GUARDRAIL: ONE session (same-day train/benchmark ~2.5h apart). The arbiter = a 2nd J/K capture on a DIFFERENT day
(EXP-14/F016: within-session wins can evaporate; session-invariance must be TESTED not asserted). Not launched
(same-sitting confirmation would leak). Integration path (later, isolated, golden-gated): voicing-led J/K decision.

## EXP-18 — JACOBIAN of the generator law: theta is MULTI-DIMENSIONAL (measured)
Per-family separation-sensitivity (AUC) of each physical observable, from raw DSP:
- J/K (n=14): dominant = **voi_rise 0.36** (voicing), then cen_rise 0.26. voicing/source is J/K's coordinate.
- Y/I (n=44): dominant = **zcr_on 0.31** (onset spectral), cen_on 0.28, cen_rise 0.22; **voi_rise 0.01 (chance)**.
=> Different families ride DIFFERENT coordinates; each family's dominant coordinate is ~useless for the other
(voi_rise: J/K 0.36 vs Y/I 0.01). MULTI-COORDINATE theta CONFIRMED, physically sensible (J/K=source/voicing;
Y/I=filter/onset-spectral, both voiced). n=14 (J/K,1-sess) / n=44 (Y/I,multi-sess); single-observable AUC; directional.
NEW Y/I LEAD: onset ZCR+centroid (a session-invariant scalar like voicing was for J/K) — the analog to test next.

## ADOPTED FRAMEWORK (user, 2026-07-06) — careful wording, separating established from hypothesis
LEVEL 1 (SOLVED): finite-prototype NN recognition obeys the order-statistic READOUT law P(minD<=d)=1-(1-F(d))^n.
LEVEL 2 (OPEN): speech determines F(d|theta); evidence shows theta is MULTI-DIMENSIONAL. Validated so far:
 - Speaking RATE = a lawful NUISANCE transformation (affine gauge on distances; classification-inert, EXP-09/11).
 - VOICING = the first validated DISCRIMINATIVE COORDINATE, for J/K (EXP-16/17; 1 session; cross-session pending).
 - Y/I is NOT representation-deficient cross-session: whole-clip DTW = 86%; NO physical feature beats it
   (onset-crop 71% EXP-14, contrast 50% EXP-15, onset-spectral 57-71% EXP-19). Y/I's within-session collapses are
   PROTOTYPE COMPETITION/recency (EXP-05/07), not a missing physical variable. Lever = loop/placement, not a feature.
 - FRICATION structure = contributes for S/F but entangled with prototype competition (EXP-05/12).
Oracle 93% > voicing 86% => voicing NOT sufficient (I(V,M;Y)>I(V;Y)); coordinates are COMPLEMENTARY not redundant.
"Breakthrough" retracted -> voicing = "first validated generator coordinate." Room for 2nd/3rd/4th coordinates.

## EXP-19 — Y/I onset-spectral CROSS-SESSION → REFUTED (whole-clip 86% wins); TWO KINDS OF WALL
v2_raw Y/I cross-session: whole-clip DTW 86% vs onset-spectral best 71% (centroid_on), zcr 57%, cen_rise 50%.
No physical feature beats whole-clip. Pooled Jacobian sensitivity (EXP-18, zcr 0.31) does NOT translate to
cross-session usability (same pooled-vs-cross-session gap as min/mean). **KEY DISTINCTION:** J/K is
REPRESENTATION-DEFICIENT (whole-clip MFCC ~50-57%, voicing needed+works) while Y/I is NOT deficient cross-session
(whole-clip 86%) — Y/I's wall is prototype COMPETITION/recency, not a missing variable. => a new physical
coordinate helps DEFICIENT families (J/K), not COMPETITION-limited ones (Y/I, lever=loop/placement). The Jacobian
now doubles as a DIAGNOSTIC: which families need physics (deficient) vs which need the loop (competition).

## EXP-20/20b — NCCF voicing upgrade: more STABLE, but classifies WORSE (honest negative)
Proper NCCF (bounded [-1,1], gain-invariant, W>=60ms per the advisor) vs the crude raw-autocorr DeltaR (EXP-16):
NCCF within-std 0.040 < 0.055 (more stable, theory holds) BUT 2-way LOO 8/14 vs old 11/14 — the 60ms window washes
out the ~20ms plosive burst (NCCF onset voicing high for BOTH J 0.94, K 0.90). My asymmetric-window + min-over-onset
"fix" made it WORSE (3-5/14), REFUTING the window-mismatch hypothesis. => rigorous NCCF did not improve classification
here; crude energy-normalized autocorr DeltaR (11/14) stays the best voicing feature. n=14 (11 vs 8 = 3 clips, same
ballpark); neither cross-session confirmed. Lesson: more-rigorous-math != better-result; kept the honest negative.

## EXP-21 — GPD left-tail test (Q1 rigorous, EVT) — refines the rate gauge
GPD (MoM) fit to lowest-15% tail of within-fast/normal/slow + between (golden):
 within-fast xi=-0.27 sig=1.83 · within-slow xi=-0.57 sig=2.54 · between xi=-0.29 sig=3.35.
- SCALE gauge CONFIRMED (independent of EXP-09): sigma_slow/sigma_fast = 1.39 ~ affine alpha 1.32.
- rate NOT a PURE gauge: |xi_fast - xi_slow| = 0.307 -> rate also DEFORMS tail SHAPE (the residual 25% EXP-09's
  affine couldn't remove). "rate = affine gauge" is half-right: scale yes, shape no.
- tail shape is GENERIC: |xi_within - xi_between| = 0.085 -> tail shape does NOT carry class -> IDENTITY = tail
  LOCATION (confirmed rigorously via EVT, consistent with the left-tail-location theory).
Caveat: MoM-GPD on ~45 exceedances is noisy (wide xi CI); sigma-ratio~alpha is a consistency check. Directional.
Q2 (gauge-invariant envelope) HELD as formalization: per-query gauge is argmin-invariant (EXP-11); a real test
needs a query deformation operator g_theta(q) — not fabricated.

## EXP-22 — GENERATOR COORDINATE ATLAS (the milestone deliverable) -> see ATLAS.md
6 families x 12 physical operators, sensitivity matrix |AUC-0.5|. STRUCTURE: three physical subspaces by phonetic
class — CONSONANT (J/K) = source/VOICING (voi_rise .28; voicing 0.01-0.16 for all vowels = consonant-specific);
GLIDE (Y/I,W/U) = transition/onset-spectral (cen_on/hf/flux); VOWEL (A/E,U/O,A/U) = filter/FORMANT (centroid .27-.49).
NUISANCE confirmed weak everywhere: duration (<0.05) + f0 (<0.23) -> rate/pitch are gauge coords (confirms EXP-09/11).
Limits: operators NOT orthogonal (spectral-correlated -> overstates dimensionality; next=orthogonalize); pooled-AUC
!= cross-session usability (map, not recognizer); 1 speaker, S/F absent (no raw). Rung-1 OBSERVATION, not law.

## EXP-25/26 — three advisor formulations tested; two runnable, both NEGATIVE (productive)
- EXP-25 TKEO (Teager-Kaiser instantaneous voicing for J/K): NEGATIVE. CV of Psi over onset: cv_30ms J=2.57 K=2.54
  (K>J claim FAILS), best 9/14 < raw-autocorr DeltaR 11/14. Reason: J is an AFFRICATE /dZ/ (the Z is frication) so
  BOTH J and K have turbulent onsets -> turbulence can't separate them; VOICING (periodicity) is the axis. Reinforces
  the voicing coordinate.
- EXP-26 path-length-K normalized DTW GPD: NEGATIVE. K-norm did NOT shrink the xi gap (|xi_fast-xi_slow| 0.240 by
  (n+m) -> 0.276 by actual K). Rate's tail-shape deformation is REAL, not an extensive-DTW path-length artifact.
  Confirms EXP-21 a 2nd way: rate = SCALE gauge, NOT a pure gauge.
- S/F spectral-centroid (frication axis): CANNOT run -- no raw S/F (features only); needs a capture. Not faked.
Both testable hypotheses refuted; negatives REINFORCE prior findings (voicing=J/K axis; rate shape-deform real).
n=14 (TKEO) / ~45 tail (GPD), 1 speaker, noisy. Discipline: tested, refuted, recorded.

## Honest caveats (both)
- Within-session LOO (mild optimistic bias); 1 speaker; small per-cell n (jkh=21); deltas ≤2 clips are noise.
- Cross-session confirmation would need the benchmark capture (query≠template, different sitting) — not run.
- Nothing here changes the product: L still adoptable; living/frozen untouched.
