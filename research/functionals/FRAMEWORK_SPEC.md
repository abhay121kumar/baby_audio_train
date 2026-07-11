# OBSERVABLE-STATE RECOGNITION (OSR) — Framework Specification v1

A first-principles specification, written to be read with NO prior context, independent of speech, independent of
MFCC, and independent of any single experiment. Every quantity is defined; every claim carries an evidence tag;
every open question is explicit. Speech is merely the FIRST domain this framework was explored in.

Evidence tags used throughout:
  [E]  Established (proof or replicated measurement) — high confidence
  [P]  Promising (measured, single-speaker/single-session) — moderate confidence
  [O]  Open (not yet tested)
  [R]  Refuted (with the refuting evidence named)

--------------------------------------------------------------------------------
## 0. SCOPE — two distinct projects (keep separate)
--------------------------------------------------------------------------------
- **Project A — NEXA (engineering).** Question: build the most reliable low-data alphabet recognizer. Metric:
  accuracy, latency, stability, continual learning, UX. Physics is useful ONLY if it improves the product.
  Posture: conservative — adopt only ideas that survived replication (currently: nearest-prototype DTW,
  continual-learning loop, prototype management, gated adoption). NO experimental operators ship.
- **Project B — OSR (this document).** Question: which observable operators preserve identity? Metric:
  understanding + replication, NOT accuracy. This spec is Project B.

The two must not be conflated: an operator can be scientifically interesting (Project B) yet not ship (Project A).

--------------------------------------------------------------------------------
## 1. DEFINITIONS
--------------------------------------------------------------------------------
- **Signal** x(t): a finite time series. (Speech waveform here; the framework is agnostic — handwriting, gesture,
  ECG, EEG, vibration, radar are all valid x(t).)
- **Operator** O: a map from a signal (or a phase of it) to an observable value, O[x] in R^k. Operators are the
  only domain-specific part of the framework.
- **Observable state** theta = (theta_1, ..., theta_n), theta_i = O_i[x]. The vector of operator outputs.
- **Class** c: the identity label to be recovered.
- **Prototype** T_i: a stored representation of a known class (a finite memory item).
- **Distance** d(x, T): a comparison between a query and a prototype in representation space.
- **Distance-distribution object** F_theta (written script-F(theta)): the distribution of distances induced by an
  observable state. Two forms: F_within(d) = distances to SAME-class prototypes; F_between(d) = to OTHER-class.
  [Conceptual shift: F is no longer "a conditional probability"; it is the OBJECT — a mapping from observable
  state INTO recognition space. Notation F_theta / script-F(theta) reflects this.]

--------------------------------------------------------------------------------
## 2. OBJECTS
--------------------------------------------------------------------------------
- **Prototype set** {T_i}, i=1..n: finite memory, may evolve over time (continual learning).
- **Lower envelope** E(x) = min_i d(x, T_i): the decision functional. The classifier is argmin over classes of
  the per-class lower envelope. [E] It is an ENVELOPE, not a centroid/mean — its gradient is zero except at the
  winner; ~2 of n prototypes are "active" for any query.
- **F_within, F_between**: the left tails of these distributions govern recognition (the min reads the tail).

--------------------------------------------------------------------------------
## 3. OPERATORS (domain-specific; speech instantiation)
--------------------------------------------------------------------------------
An operator is (a) a physical measurement and (b) an ACOUSTIC PHASE it is bound to. [E] An operator applied to the
wrong phase injects common-mode noise (measuring a coda property across a shared vowel prefix dilutes it).

Phase anchoring (rate-invariant by construction): partition x by cumulative energy P[n] = (sum_{i<=n} E[i]) / total.
  onset = [0, P=0.15], nucleus = [0.15, 0.80], coda = [0.80, 1.0]. [P] energy-anchoring > fixed/proportional
  windows where the window was mis-placed (Y/I onset 71->79% cross-session), but does not by itself rescue a
  session-volatile observable.

Speech operators identified (with region):
  - VOICING / periodicity (source excitation) — onset region.
  - RESONANCE / spectral centroid (vocal-tract filter) — nucleus region.
  - TURBULENCE / high-frequency frication centroid — coda region.
  - TRANSITION / spectral flux, onset-spectral — onset region.
  - amplitude dynamics, DURATION, PITCH — whole/nucleus (these are NUISANCE, see atlas).

--------------------------------------------------------------------------------
## 4. READOUT LAW (domain-INDEPENDENT) — [E], high confidence
--------------------------------------------------------------------------------
For finite-prototype nearest-neighbor recognition with n prototypes drawn with per-prototype distance CDF F(d):

        P(min_i d <= d0) = 1 - (1 - F(d0))^n              (order statistics)

Consequences (all [E]):
  - The MEAN/bulk statistic and the MIN/decision statistic can DISAGREE on the same representation (argmin over
    means != argmin over mins). Analysis tools built on means (silhouette, centroids, within/between ratios) do
    not transfer to a min-based decision.
  - Coverage (growing n) amplifies the LEFT TAIL: F_min(d) = 1 - (1-F(d))^n. Diminishing returns follow directly.
    Effective, not raw, prototype count matters (correlated prototypes saturate early).
  - Identity lives in the left-tail LOCATION, not its shape (the tail shape is a generic background).
  - VARIANCE != DISCRIMINATION: the largest-variance direction of the observable state is typically NOT the
    identity-bearing one.
This law contains NO speech. It holds for any recognizer that is a min-over-finite-prototypes in some distance.
That is the conjecture: the READOUT law is domain-independent; only the OPERATOR ATLAS is domain-specific. [O]

--------------------------------------------------------------------------------
## 5. OBSERVABLE ATLAS (domain-specific) — [P], moderate confidence
--------------------------------------------------------------------------------
The atlas is a map OPERATOR -> the classes it separates, in a given region. It is the domain-specific content.

Speech atlas v1 (ONE speaker, Phase I) — operator-primary:
  VOICING     (onset)   -> consonant voicing pairs  (measured: J/K; predicted: B/P, D/T, G/K, V/F, Z/S)  [P]
  TURBULENCE  (coda)    -> fricatives               (measured: S/F, AUC 0.90; predicted: SH/CH, S/TH)     [P]
  TRANSITION  (onset)   -> glides                   (measured: Y/I, W/U)                                   [P]
  RESONANCE   (nucleus) -> vowels                   (measured: A/E, U/O, A/U)                              [P]
  NUISANCE    (rate/pitch/loudness/duration) -> separates NOTHING; acts as a GAUGE                         [E]

Structural findings:
  - Effective dimensionality ~6-7 independent coordinates (participation ratio; panel-dependent).  [P]
  - Identity is MULTI-LOCAL: an operator can be a strong coordinate for one class-family and pure nuisance
    globally (voicing: local-strong for J/K, global-weak because most classes are voiced). No STRONG global
    invariant exists; the weak global one is spectral character.  [P]
  - Nuisance gauges (rate/pitch/loudness) confirmed by three independent methods (affine QQ, EVT/GPD scale,
    identity/nuisance F-ratio).  [E for "they are gauges"; P for the exact deformation model]
  - Rate deforms the distance distribution: an affine SCALE gauge (confirmed) PLUS a genuine tail-SHAPE
    deformation (not a path-length artifact). Rate is a gauge on scale, NOT a pure symmetry.  [P]

--------------------------------------------------------------------------------
## 6. VALIDATION PROTOCOL (Phase II)
--------------------------------------------------------------------------------
> Phase II is NOT intended to improve recognition accuracy. Its purpose is to determine WHICH parts of the
> observable-state framework replicate across sessions, speakers, and languages.

Evidence ladder: Observation -> Hypothesis -> Replication -> Generalization -> Law. Most atlas claims are at
rung 2 (Hypothesis). Targets, capture-gated, pre-registered predictions in PHASE2_CHARTER.md:
  T1 internal (different-day, same speaker): atlas dominant coordinate per family, ~6-7 dimensionality, readout-law
     fit, cross-session voicing — all must reproduce. Falsification: a family's dominant coordinate changing across
     sessions => it was a session artifact.
  T2 cross-speaker: does the atlas RANKING survive a new vocal tract (not accuracy)?  [O — the decisive test]
  T3 cross-language: same atlas modulo phonemes => speech physics, not one language.  [O]

--------------------------------------------------------------------------------
## 7. OPEN QUESTIONS (explicit)
--------------------------------------------------------------------------------
- **Causality / network structure of the observable state.** [O] PCA gives variance; the Jacobian gives
  sensitivity; NEITHER gives causality. If one intervenes on theta_i (change ONLY voicing, hold the rest),
  do other theta_j move? If yes, the observable state is not a VECTOR but a directed GRAPH theta_i -> theta_j (a
  network). This requires INTERVENTION data (controlled elicitation), not observation — untestable on passive
  recordings. This is the next scientific question.
- **Generator law.** [O] What production physics produces the observables? (Recognition-space measurements do not
  reveal production-space dynamics.) EVIDENCE (probe_production_inversion): audio-only source-filter inversion is
  ILL-POSED for the true state — F1 recoverable (+-3-29 Hz across LPC order) but F2/F3 model-dependent (O's F2
  swings +-1787 Hz); LPC-residual source barely separates J/K (0.29 vs 0.23). DISTINCTION: a coarse CONSISTENT
  observable (fixed-order formant, direct-autocorr voicing) is recoverable (the atlas uses these) but the TRUE
  articulatory state is NOT invertible from audio -> the generator law needs a DIRECT articulatory sensor (new
  modality, hardware-gated), not more audio processing or a new "bit". [1 speaker, small n; vowel-dependent (E
  well-posed) -> directional.]
- **Domain-independence of the readout law.** [O] Does the same hierarchy hold for handwriting / ECG / radar with
  only the operators swapped?
- **Atlas replication.** [O] T1/T2/T3 above.
- **Per-coordinate fusion.** [O] Does adding an atlas coordinate FIX multi-class placement (not just 2-way)?
  Tested only for J/K voicing (complementary: oracle 93% > voicing-alone 86% > MFCC 50%).

--------------------------------------------------------------------------------
## 8. REFUTED (do not retry) — with the refuting evidence
--------------------------------------------------------------------------------
[R] "MFCC is simply bad" (it is not; it is deficient only where a physical variable is absent, e.g. voicing).
[R] Trajectory-shape distances (SRVF/arc-length) beat DTW — they do not.
[R] A single linear autonomous dynamical law (Koopman/DMD spectrum) explains identity — near chance.
[R] Monotone per-query distance normalization (incl. rate-normalization) improves classification — argmin-invariant.
[R] Onset cropping generalizes cross-session — session-volatile.
[R] A single global identity invariant / conservation law — identity is multi-local.
[R] TKEO turbulence separates J/K — both are turbulent (J is an affricate); voicing is the axis.
[R] Path-length-K normalization removes the rate tail-shape deformation — it does not (deformation is intrinsic).
[R] NCCF (rigorous) auto-improves the crude voicing feature — more stable but classifies worse (window trap).

--------------------------------------------------------------------------------
## 9. NAMING
--------------------------------------------------------------------------------
Framework name is deliberately NOT speech-tied: OBSERVABLE-STATE RECOGNITION (OSR). Speech is the first domain;
the readout law is (conjectured) domain-independent, the operator atlas domain-specific.

--------------------------------------------------------------------------------
## APPENDIX — evidence pointers (for auditors)
--------------------------------------------------------------------------------
Readout law: RESULTS.md EXP-06. Lower envelope: EXP-07/10. Atlas: EXP-22/24/27, ATLAS.md. Dimensionality: EXP-23.
Rate gauge/deformation: EXP-09/21/26. Voicing (J/K): EXP-16/17. S/F coda centroid: EXP-27. Phase-anchoring: P2-01.
Refutations: EXP-02/03/11/14/15/25/26. Full narrative: RESULTS.md; theory: THEORY_left_tail_envelope.md;
phase boundary: PHASE1_COMPLETE.md / PHASE2_CHARTER.md.
