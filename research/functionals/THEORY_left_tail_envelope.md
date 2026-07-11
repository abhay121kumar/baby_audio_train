# THEORY — recognition = evolution of the lower envelope of the left-tail distance distribution
Emergent from EXP-01..06 (2026-07-06). Driven by data, not intuition. Origin: user's order-statistics insight;
confirmed by EXP-06. This REPLACES the earlier scattered "A/B/C hypotheses" and the wrong "data is binding".

## Objects
- F_w(d) = P(D_within < d), F_b(d) = P(D_between < d)   — the left-tail distance distributions.
- Decision (finite-memory NN): E(x) = min_i D(x, T_i)   — a LOWER ENVELOPE, not a mean/centroid.

## The governing equation (CONFIRMED, EXP-06, MAE ~3.6 pts)
- Order statistics: for n prototypes, F_min(d) = 1 - (1 - F(d))^n.
- Learning curve acc(k) = P(min_k D_w < min_k D_b), predicted from F_w,F_b ALONE (no speech/MFCC in the predictor)
  to ~3 pts on S/F (3.2), J/K (2.8), Y/I (4.7). => coverage-improvement IS extreme-value amplification of the
  left tail. The representation enters ONLY through the shape of F.
- Hazard h(d)=f(d)/(1-F(d)) at the left tail = the GAIN of prototype growth.

## Confirmed facts
1. Lower-envelope: only ~2 of 13-19 prototypes are within +2.0 of the winner per query. ~99% of the cloud is
   irrelevant to any decision. Continual learning shapes the ENVELOPE of the left tail, not a cloud/centroid.
2. Bulk is blind (AUC P(D_w<D_b)=0.55-0.62): the MEAN carries ~nothing; all identity is in the left tail.
3. The model MISSES exactly where prototypes are CORRELATED: Y/I plateaus (~74%) while iid predicts ~84% →
   effective independent coverage < n. So the governing object = F + EFFECTIVE INDEPENDENT COVERAGE.

## What it unifies (all emerge from this one object)
- min vs mean disagree (EXP-01): envelope != centroid.
- drain moves (F007/L4): the envelope is edited locally by each prototype.
- coverage helps variably (EXP-05): different hazard/effective-coverage per family.
- continual learning changes boundaries without changing the representation: it reshapes the envelope.
- A/B/C collapse: S/F = independent heavy tail (coverage amplifies); Y/I = correlated tail (saturates → reshape);
  J/K = intermediate.

## Two levers to improve WITHOUT big data — both act on F (same equation, opposite sides)
- (L1) fill the WITHIN left tail with INDEPENDENT renditions (the continual-learning loop — but diverse, not
  redundant; Y/I's lesson: redundant coverage saturates).
- (L2) push the BETWEEN left tail RIGHT via a representation/metric change (e.g. onset weighting for Y/I; or a new
  physical feature for J/K). This is the math/physics-discovery lane — it targets F_b's left tail, the governing
  quantity, NOT the mean.

## Falsifiable next tests (build ON the theory)
- T1: measure EFFECTIVE prototype independence per family (e.g. rank/eigengap of the within-class distance/Gram
  matrix); predict which families saturate. Y/I should show low effective-n; S/F high.
- T2: verify L2 mechanistically — does onset-weighting for Y/I actually push F_b's left tail right (not just raise
  accuracy)? If yes, representation changes are confirmed to act through F, unifying with coverage.
- Scope/caveats: iid order-stat model is FIRST-ORDER (correlation is the next term); n=14-20, 1 speaker,
  directional; this is a MODEL of recognizer behavior that says WHAT to optimize (F's left tail), not yet a new
  recognizer.

## UPDATE — two-level theory + new observables (EXP-07 + user reframe, 2026-07-06)
Two LEVELS (key organizing insight):
- READOUT LAW (SOLVED, universal): acc(k) via 1-(1-F)^n. ZERO speech in it — pure order statistics. Explains the
  recognizer. Done.
- GENERATOR LAW (OPEN — the real speech problem): F(d | theta), theta=(articulation,excitation,transition,speaker,
  environment). Coverage acts on the order statistic; representation alters the theta->F map; physics changes theta.

NEW OBSERVABLES (replace raw distance; EXP-07):
- active-set |A(x)| on WRONG queries: Y/I=2.0 (ambiguous/competition) vs S/F,J/K=1.0 (confident-wrong) -> the KIND
  of failure is visible in competition, not distance.
- effective-rank/n: Y/I lowest 0.40-0.44 vs 0.46-0.56 -> Y/I most redundant coverage (MILD).
- within 2-split ratio: Y/I lowest 1.40-1.42 -> MULTIMODALITY RULED OUT for Y/I (continuous; matches old V2).
- envelope-relevance: S/F 79% ever-winner vs Y/I 65% -> ~35% of Y/I prototypes envelope-redundant.

Y/I iid-violation MECHANISM (measured, not assumed): redundancy/correlation SUPPORTED (mild) + competition-
ambiguity failure signature; multimodality REFUTED. n=14-20 directional; effect sizes modest.

CONTINUAL-LEARNING REFRAME (theory-derived, precise, implementable): keep a prototype iff it CHANGES THE LOWER
ENVELOPE of F_within (ever a winner / fills an uncovered left-tail region), NOT by a heuristic threshold. O4: ~35%
of Y/I prototypes never win -> prunable. Follows directly from E(x)=min_i D being an envelope. (Research-stage;
production loop untouched.)

OPEN PROBLEM cleanly stated: decision side done (readout law). Remaining science = the GENERATOR LAW F(d|theta) +
the levers that reshape it: (L1) independent coverage fills F_within's left tail; (L2) a representation/physical
feature pushes F_between's left tail right. Both act through F, from opposite sides.

## CONFIRMED (EXP-08, 2026-07-06)
- **L2 mechanism CONFIRMED (theory's first successful prediction):** onset-weighting on Y/I pushes F_between's
  left tail RIGHT (mean min-between +3.0) MORE than it moves F_within (−2.1); margin doubles 4.2→9.3; acc 70→85.
  A representation change IS an F-deformation → coverage (L1) and representation (L2) are the SAME operation on F
  from opposite sides. UNIFIED.
- **Generator law F(d|theta) — first lawful axis found = SPEAKING RATE.** Cross-letter-consistent: fast renditions
  are always tightest (avg-rank 2.0, std 1.26), slow always at the manifold edge (4.8, std 1.17); loudness/pitch
  scatter (not lawful). So theta_rate lawfully deforms F's left tail (slow→edge = the project-wide slow failures).
  This is the first empirical term of the generator law. Magnitude modest; ordering-consistency is the signal.
- Scope: n=15-20, 1 speaker, onset=crude proportional 1/3, rate effect modest-but-consistent. Directional.

## INVARIANT + PERSISTENCE (EXP-09/10, 2026-07-06) — the vertical deepening
- INVARIANT: rate is an AFFINE GAUGE on F (slow ≈ 1.32*fast − 3.3, R²=0.99; affine removes 75% of the gap). The
  standardized SHAPE is invariant but GENERIC (within-vs-between null 0.051 ≤ rate-collapse 0.083) -> shape is NOT
  identity. => identity = class-conditional LEFT-TAIL LOCATION; rate is a coordinate change on it. No conserved
  scalar above the distribution — the location is it. Actionable: RATE-NORMALIZED distances (divide alpha, subtract
  beta) could remove the slow-edge penalty with NO data (untested lever; targets the oldest failure).
- PERSISTENCE: P_i = Pr(T_i on the envelope under perturbation). corr(instantaneous,persistence)=0.85; hidden-
  critical prototypes exist but rare (1/48), truly-dead 3/48; hidden-criticality grows with prototype count.
  => keep by PERSISTENCE, not current-winner; matters more at product scale.
- CONSERVED STRUCTURE (synthesis): the structurally-essential prototypes are GAUGE-INVARIANT ENVELOPE MEMBERS —
  on the lower envelope AND robust to both prototype perturbation (Q2) and the rate affine gauge (Q1). This is the
  deepened continual-learning criterion.
- READOUT LAW qualifier (accepted): it is the readout law FOR finite-prototype nearest-neighbor recognition; a
  different decision architecture changes the universal law.

## ADOPTED FRAMEWORK + JACOBIAN (EXP-18/19, user-refined, 2026-07-06)
LEVEL 1 (SOLVED): finite-prototype NN recognition obeys P(minD<=d)=1-(1-F(d))^n (order statistics; no speech).
LEVEL 2 (OPEN): speech determines F(d|theta); theta is MULTI-DIMENSIONAL (source, filter, transition, timing,
articulation). Each wall family probes DIFFERENT coordinates — MEASURED Jacobian (per-family separation-sensitivity):
  J/K: dominant = voi_rise 0.36 (VOICING/source); Y/I: dominant = zcr_on 0.31 (onset spectral); voi_rise for Y/I
  = 0.01 (chance). Different rows -> multi-dim theta confirmed.
VALIDATED COORDINATES (careful wording):
 - RATE = lawful NUISANCE gauge (affine on distances; classification-inert).
 - VOICING = FIRST VALIDATED DISCRIMINATIVE COORDINATE, for J/K (1 session; cross-session pending). Oracle 93% >
   voicing 86% => NOT sufficient (complementary, not replacement). "Breakthrough" -> "first validated coordinate."
 - Y/I = NOT representation-deficient cross-session (whole-clip 86%; no feature beats it) -> its wall is prototype
   COMPETITION/recency, lever = loop/placement, NOT a physical coordinate.
 - FRICATION = contributes for S/F but entangled with placement.
TWO KINDS OF WALL: representation-DEFICIENT (J/K — MFCC lacks the variable -> supply a physical coordinate) vs
COMPETITION-limited (Y/I — MFCC sufficient -> loop/placement). The Jacobian is the DIAGNOSTIC that tells them apart.
Physics approach is VALIDATED but BOUNDED: it helps deficient families, not competition-limited ones. Pooled
Jacobian sensitivity != cross-session usability (must test, EXP-19).
