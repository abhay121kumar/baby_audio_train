# METHODS + WHY THE CEILING (functionals track, 2026-07-06)
Every algorithm used across the recognizer + EXP-01..04, the math, why, outcome, and the honest ceiling analysis.

## 0. Baseline system (what everything is measured against)
- **MFCC(x):** pre-emphasis y[n]=x[n]−0.97x[n−1] → 25ms/10ms frames × Hamming → |FFT|² → 26-band mel → log → DCT
  → keep C1–C12 + ΔC1–C12 = **24-dim**, DROP C0/ΔC0, peak-normalize, CMN OFF.
  WHY drop C0: C0=frame energy, std ≈ 8.6× the other coeffs → Euclidean distance was dominated by LOUDNESS not
  vowel shape. Dropping it: golden 87→100/105. WHY CMN off: on sustained vowels CMN subtracts the mean and erases
  the static formant structure (every frame ≈ identical). WHY peak-norm: mic-distance invariance.
- **DTW(X,Y):** cost c[i,j]=‖x_i−y_j‖²; accumulate d[i,j]=c[i,j]+min(d[i−1,j],d[i,j−1],d[i−1,j−1]);
  distance = d[N,M]/(N+M) (LENGTH-NORMALIZED). WHY: aligns different speeds/lengths; the /(N+M) removes the "long
  clip = big distance" bias (this is why the "DTW penalizes long queries" theory was refuted — it's divided out).
- **Decision:** score(tok)=min over that token's templates of DTW(query,template); predict argmin_tok; accept if
  min<REJECT=25. WHY min (not mean): per-style templates are deliberately diverse; min picks the matching style;
  mean punishes that diversity (measured: min 79% > mean 65%).

## 1. EXP-01 — min-vs-mean functional divergence (R)
- MATH: for query x, μ_t = mean_j DTW(x,T_t^j), min_t = min_j DTW(x,T_t^j). own=truth, rival=argmin_{t≠own} min_t.
  **R = (μ_rival−μ_own)/(min_rival−min_own).** R<0 ⇔ argmin(min) and argmin(μ) disagree.
- ALGO: leave-one-out over 87 templates; per query compute min & μ to every token.
- WHY: silhouette/geometry are MEAN statistics; recognition is a MIN (extreme order) statistic. Test if they diverge.
- OUTCOME: **33% disagree** (43% on new j/k/h), bidirectional; DTW-min 79% vs mean 65%. Of 18 min-errors: 6 the
  mean would fix (decision/tail-caused), 12 both wrong (real overlap). ⇒ analysis-functional ≠ decision-functional.

## 2. EXP-02 — speed-invariant trajectory shape (SRVF / arc-length)
- MATH: arc-length = resample the curve uniformly in cumulative path-length Σ‖Δx‖ to N points (removes speed);
  SRVF q(t)=β̇/√‖β̇‖. Compare with Euclidean 1-NN.
- WHY: if identity = the speed-invariant SHAPE of the trajectory, a reparametrization-invariant distance should
  beat DTW on fast/slow.
- OUTCOME: arc-len ≈ DTW overall, WORSE on slow (70 vs 80%); SRVF 44.8%. REFUTED. Reason: DTW already has PARTIAL
  time-warp invariance = the right amount; full speed-removal discards duration, which carries identity.

## 3. EXP-03 — dynamical generating law (Koopman/DMD)
- MATH: PCA to shared R=5 latent; fit linear flow x_{t+1}=A x_t via A = X1 · pinv(X0); invariant = eigenvalues
  λ of A; damping ratio ζ=−Re(μ)/|μ| with μ=log λ (dimensionless → intended rate-invariance).
- WHY: compare the LAW that generated the utterance, not the sampled points.
- OUTCOME: near chance (within 15%, cross-session 24.5% vs DTW 59%); |λ|≈1 for EVERY letter; not rate/session-
  stable. REJECTED — but ONLY the single-linear-autonomous operator. Nonlinear/forced/hybrid untested (ill-posed
  at 20–40 frames). "Identity in targets not law" retracted as a false dichotomy (target = attractor of F).

## 4. EXP-04 — segment/regime localization
- MATH: proportional split (rate-normalized) onset[0,⅓]/nucleus[⅓,⅔]/coda[⅔,1]; DTW restricted to each regime;
  2-way LOO 1-NN vs whole-clip.
- WHY: test if the wall-pair cue is temporally localized in one regime.
- OUTCOME: **Y/I onset 85% > whole 70% (CONFIRMED, cue in onset); J/K whole best (no localization); S/F 2-way
  92.9% (NOT a representation wall — multi-class placement).** The "wall" decomposes into 3 different problems.

## WHY WE CANNOT (reliably) IMPROVE THE WALL LETTERS — the ceiling, in binding order
The whole paradigm is `speech → φ(x) → distance → argmin over stored prototypes` = **memorize + compare**. Its
ceiling is a STACK of constraints, most-binding first:

1. **DATA (the binding constraint).** ~7–11 renditions/letter, 1 speaker, ~1–2 sessions. At this scale: the min
   over 7 prototypes is high-variance; every richer model (nonlinear dynamics, learned embedding) OVERFITS or is
   ILL-POSED (can't fit a vector field from 20–40 frames); every delta ≤2–3 clips is noise; cross-speaker
   untested. No algorithm beats a data shortage — this is why all results are "directional."
2. **DECISION RULE (min over few prototypes = Voronoi).** Boundary is set by prototype PLACEMENT, not class
   geometry; one intruding prototype flips a decision (EXP-01); it diverges from the geometry we reason with 33%
   of the time. Continual learning MANAGES coverage but can't remove the variance.
3. **REPRESENTATION (whole-clip dilution).** Whole-clip matching averages short discriminative segments against
   the shared nucleus. LEAST binding — EXP-04 shows it's fixable for Y/I (onset) and ABSENT for S/F.
4. **PARADIGM (the deepest).** Memorize+compare generalizes only NEAR stored examples. The only known way to
   generalize beyond them is to LEARN THE PROCESS from massive data (big ASR) — the road we deliberately reject.

**So the honest statement:** we CAN improve in narrow, proven ways — continual learning (coverage: U 53→100%),
Y/I onset-weighting (EXP-04), S/F prototype/decision management (Option-1). We CANNOT reliably break the wall
families with the current paradigm at the current data scale, and the #1 reason is DATA, not cleverness. Breaking
the ceiling needs either (a) much more data per letter + a learned process model (abandons our niche), or (b) a
genuinely new SENSING modality (Box C). Within "physics/math + few examples + comparison," reliability lives near
what we've stored — and the wall letters are exactly where the stored region isn't dense/separable enough.

## CORRECTION — EXP-05 RETRACTS "data is the binding constraint" (2026-07-06, user-mandated + evidence)
The section above led with "DATA is the #1 constraint." EXP-05 tested that directly (Hyp A coverage vs Hyp B/C
representation) on EXISTING data via the left-tail distance distribution F(d)=P(D<d) + a subsample learning curve.
RESULT — it is NOT uniformly data:
- BULK distance is blind for ALL wall pairs: AUC=P(D_within<D_between) = 0.56-0.62 (0.5=coin). The mean carries
  ~nothing; recognition rides on the LEFT TAIL (min) alone. -> F(d)'s left tail is the governing object.
- Learning-curve SHAPE (not AUC) is the A-vs-B discriminator:
  * S/F  = COVERAGE-limited (Hyp A): acc 57->94%, still rising -> the loop (a few renditions) helps; NOT big data.
  * Y/I  = READOUT-limited (Hyp C): whole-clip plateaus/declines at ~74%; more data won't help the whole-clip
           metric, but the info exists in the onset (EXP-04, 85%) -> fix = a MATH/metric change (onset weighting).
  * J/K  = partial: coverage to ~83% then saturates; residual is representation.
CORRECTED CEILING STATEMENT: some failures are coverage-limited (loop-fixable, not data-scale), others are
readout/representation-limited (more data won't help -> needs a new mathematical readout or physical
representation of information already present). The per-family map is the value: it aims the physics/math search
at exactly Y/I (readout) and J/K (residual), and leaves S/F to the existing loop. My "data is binding" was the
same over-generalization error caught before; retracted.
