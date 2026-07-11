# How is speech physically created? — measured on Nexa's own captures

**Date:** 2026-07-09 · **Track:** isolated research (Box C / physics), reads `eval/v2_raw` +
frozen `enroll_letters._analyze/SR` READ-ONLY; writes nothing production. **No production code
changed; 272 tests pass.**

## Question
"How is speech physically created?" — answered empirically, not asserted.

## Answer (confirmed)
Speech is created by the **SOURCE–FILTER** mechanism:

```
   lungs push air  ->  VOCAL FOLDS vibrate, chopping the flow into periodic puffs
                       = the SOURCE: a buzz at fundamental frequency F0 (= pitch)
                   ->  the VOCAL TRACT (pharynx/tongue/lips) resonates, boosting some
                       frequencies = the FILTER: formants F1,F2,F3 (= the sound's identity)
                   ->  radiated from the lips as the pressure wave we record.
   speech  =  SOURCE (sets pitch)   x   FILTER (sets identity)
```

Two source vs filter knobs are **independent**: change vocal-fold rate → pitch changes,
identity doesn't; change tract shape → identity changes, pitch doesn't.

## Follow-up (2026-07-09): "are we measuring the right quantity?" — user challenge
The user objected that exp01/02 measured the acoustic **output** (formants/spectra) — a *description
of the effect*, structurally like Ptolemy fitting circles to the observed sky. The physical **cause**
is the vocal-tract **geometry in motion** (area function A(x,t) reshaped by articulator gestures);
formants are just its eigenfrequencies. exp03 (`exp03_variables.py`,
`logs/research-speech-physics-variables-20260709.log`) *changed the modeled variable* to tube geometry
via LPC→reflection-coefficient→area-function inversion. **The change of variable largely FAILED its own
tests — recorded honestly, not rescued:**

| Test | Hypothesis | Result | Verdict |
|------|-----------|--------|---------|
| Recover tube shape | constriction location per vowel | all vowels' min area → section 15/15 (pre-emphasis/orientation artifact) | **degenerate — no clean geometry recovered** |
| Geometry vs formants (LOO) | static shape ≥ formants | static shape **59.7% < formants 67.5%**; **trajectory 72.7%** | static geometry **worse**; only **motion** helped |
| Speaker-invariance | normalized shape drifts less under tract-length change | shape **27.5%** drift vs formants **10.6%** | **refuted** (my inversion is unstable) |

**What actually survives:** (1) the temporal **trajectory** beat every static representation
(72.7% > 67.5% > 59.7%) → the real change of variable is **time/dynamics (gestures)**, not a static
snapshot in *any* coordinate system — independently matching the project's own **F015** (discriminative
info is temporally localized). (2) I concluded from exp03 that "the mic measures the effect, so you need
a different sensor." **That was a non-sequitur — RETRACTED by exp04 (see below).**

### exp04 (2026-07-09): the inverse-problem test — "effect ≠ cause-inaccessible" (user was right)
The user rejected the sensor conclusion with astronomy (star T/composition/velocity/mass all inferred
from light alone), seismology, and ECG. Correct: what makes those inverse problems solvable isn't a
better sensor — it's a **forward model + priors/regularization + invariants + measurement diversity**,
none of which exp03 used. `exp04_inverse_problem.py`
(`logs/research-speech-physics-inverse-20260709.log`) applied the astronomer's moves to the same mic data:

| Representation | dim | identity (LOO) | nuisance-drift (±12% tract length) |
|---|---|---|---|
| absF [F1,F2,F3] (the effect) | 3 | 67.5% | 0.953 |
| logF [ln F1,2,3] | 3 | 70.1% | 0.937 |
| **dlogF [log-formant ratios] (INVARIANT)** | 2 | **66.2%** | **0.180** |
| k reflection coeffs (well-posed state) | 16 | 70.1% | 1.092 |
| cum-log-area (exp03's parametrization) | 16 | 55.8% | 0.631 |
| cum-log-area + smoothing | 16 | 55.8% | 0.585 |

- **A. Invariant extraction (line-ratio / Doppler move):** log-formant *differences* cut the length
  nuisance by **81%** (0.953 → 0.180) while keeping identity flat (66.2 vs 67.5%). Log-formants *alone*
  don't help (0.937) — it's the *difference* that cancels uniform scaling. **The nuisance I said needs a
  new sensor is removable from the mic alone.**
- **B. Parametrization:** the well-posed state `k` recovered **70.1%** identity vs exp03's cumsum-area
  **55.8%** → exp03 lost identity on the *math* (cumsum ill-conditioning), not the problem. But `k` is the
  *most* nuisance-sensitive → the nuisance is beaten by the **invariant**, not by recovering the state.

**Corrected conclusion (endorsing the user):** "the microphone measures the effect" does **not** imply
"the cause is unreachable." Cause-relevant, nuisance-free information is recoverable from the mic via the
astronomer's toolkit — a physical **invariant** (dlogF here) and a **well-posed parametrization** — not a
new instrument. exp03's failure was naive unregularized inversion. The Newton/Einstein move here is a
change of *variable to the physics-invariant*, done on the existing signal. **Honest limits:** dlogF's
invariance is partly true by construction (log-difference cancels uniform scaling), so the real test is a
**genuine 2nd speaker** (non-uniform differences) — n=77, 1 speaker, *simulated* length change → directional.
A different sensor (EMA/MRI/EGG) may still add value, but it is **not required** to infer the cause.

### exp05/exp06 (2026-07-09): identifiability — "does the wave contain enough info to recover the state?"
Answered with a controlled **round-trip** (ground truth exact because we synthesize it):
known tube A_true → forward synth → wave (+degradation) → LPC inverse → A_est; recovery error measured
directly. `exp05_identifiability.py`, `exp06_ambiguity.py`; logs `…-identifiability-…log`, `…-ambiguity-…log`.

**Answer: YES for the identity-bearing state, with quantified bounds and conditions.**

| Evidence | Result |
|---|---|
| machinery (noiseless, matched order) | 0.33 Hz formant error, 0.05 dB LSD → forward/inverse consistent |
| realistic (impulse train @ real F0, windowed, matched) | **11.4 Hz** formant error (≪ 60–120 Hz JND); k-corr 0.90–0.99 |
| source invariance (impulse/train/jitter/whisper) | 0.3–18.8 Hz → state recovers without knowing the source |
| noise sweep | within JND to **~20 dB SNR** (40→12.6, 30→25, 20→70, 10→171, 0→341 Hz) |
| real-data test-retest | within-vowel 136.9 Hz vs across-vowel 286.5 Hz (**ratio 2.09**) |

**Two of my own script captions were wrong — corrected here (numbers over adjectives):**
- exp05 Test-4 printed "fine detail not recoverable (Atal)" — **refuted by its own data**: high-order
  reflection coeff recovered at 0.99 at matched order. Inside the all-pole model, at adequate order, the
  state is *fully* identifiable. The order sweep only shows you need enough order (q=6 → 1600 Hz, q=16 → 11 Hz).
- exp06 Test-2 printed "identity still recovered" under model mismatch — **the number is 456.8 Hz**, far
  above JND. Correct lesson: recovery is **conditional on adequate model order**; under-modeling loses
  identity too. The real ambiguity is model/measurement-resolution, not intrinsic to the in-model state.
- exp06 Test-1 **holds**: perturbing poles >3.5 kHz moves F1–F3 by **0.0 Hz** but the area state by 0.768 →
  the identity subspace genuinely under-determines the full geometry (a real blind direction).

**Precise verdict:** the wave carries enough information to recover the identity-bearing physical state
(resonances / gross tube shape) approximately and robustly — *given* adequate model order and SNR ≳ 20 dB —
but does **not** uniquely determine fine/high-frequency geometry (bounded, characterized ambiguity). Exactly
the astronomy parallel: light yields a star's temperature/composition/velocity robustly, not every atom's
position. **Caveats:** all-pole/lossless/no-nasal model, 1 speaker, ground-truth tubes are themselves LPC
estimates; the round-trip tests forward-map invertibility (the question asked) — directional, not field-grade.

### exp07/exp08 (2026-07-09): DISCOVERY — "can we discover the state variables from the sound itself?"
This is discovery, not recovery (exp05/06 *assumed* the variables). Substrate = the **raw power spectrum**
(Fourier is a general basis, not a speech model; no LPC/MFCC input), unsupervised PCA; physical quantities
(F0/formants) measured **separately** and used **only to interpret** discovered axes, never as input.
`exp07_discovery.py`, `exp08_decode.py`; logs `…-discovery-…log`, `…-decode-…log`.

**Answer: PARTIALLY YES — the FILTER variables discover themselves; the SOURCE variable (pitch) does not, under linear methods.**

- **Low-dimensional manifold:** 513 frequency bins → participation ratio 2.1, nonlinear MLE id 5.8, 95% var
  in 13 dims. Few state variables, discoverable in principle.
- **Filter variables + loudness emerge unsupervised:** F2 on PC3 (|r|=0.85, decode R²=0.85), energy on PC1
  (|r|=0.86, R²=0.93), F1 distributed (|r|=0.48, R²=0.66). A formant became a data-driven axis without ever
  being told about formants.
- **Pitch (F0) does NOT emerge:** spectral |r|=0.28 / R²=0.32; and my proposed rescue — discovery on the
  model-free waveform **autocorrelation** — also failed (|r|=0.28, R²=0.31). Source and filter did **not**
  separate. Vowel categories partly self-organize (k-means purity 56%, chance ~20–35%).

**Two of my script captions were wrong (again) — corrected:** exp07's verdict implied source–filter
emerged; it did not (F0 didn't separate). exp08 predicted F0 would emerge in the ACF view; it did not.
**The honest mechanism:** pitch is a *shift/peak* feature (the harmonic comb / periodicity peak moves with
F0) — a *nonlinear* phenomenon no *linear* decomposition of the spectrum or autocorrelation can surface as
one axis; extracting it needs an explicit nonlinear operator (peak-pick/argmax), which is why all pitch
trackers are nonlinear. Formants are a near-linear spectral-envelope phenomenon, so they self-organize.

**Verdict:** the physical state variables ARE discoverable from the sound itself — but **not all by the same
unsupervised chart.** The vocal-tract filter (identity-bearing resonances) + loudness surface from a linear
decomposition of the raw spectrum; the glottal source (pitch) requires a nonlinear periodicity operator.
"Discover from the sound" is true, with structure: different physical variables live in different model-free
representations of the same wave. **Caveats:** linear PCA, |FFT|² drops phase, F0 probe is noisy (octave
errors can understate F0), 1 speaker, n=77 → directional; nonlinear manifold learning for pitch is untested.

### exp09 (2026-07-09): DYNAMICAL SYSTEM — "hidden state evolving in time, mic = observation?"
The user's correct critique: exp01–08 collapsed TIME (mean spectrum/formants = static snapshot). This
tests the state-space framing z(t+1)=f(z(t)), y(t)=h(z(t))+e on the TIME SERIES, with **parallel formulas
across parallel state variables** and the null controls that decide it. Cross-session (train 105511, test
122553; vowels), one-step prediction skill = 1 − MSE_model/MSE_memoryless. `exp09_dynamical.py`,
log `…-dynamical-…log`.

**Answer: YES — for the sustained-vowel regime tested.** Skill table:

| observable | persist | AR2 | AR3 | LDS5 | LDS8 | kNN |
|---|---|---|---|---|---|---|
| SPEC(32) | 0.91 | 0.92 | 0.92 | 0.88 | 0.88 | 0.85 |
| LPC(12) | 0.73 | 0.77 | 0.77 | 0.70 | 0.75 | 0.67 |
| FORMANT(3) | 0.35 | 0.49 | 0.49 | — | — | 0.42 |
| ENERGY(1) | 0.96 | 0.98 | 0.98 | — | — | 0.95 |

- **P1 determinism PASS:** all observables predictable ≫ memoryless (0.49–0.98 vs 0).
- **P2 finite state PASS:** AR saturates by order 2–3 (~20 ms memory); reduced-rank LDS recovers most
  skill at hidden dim ~5–8 → low-dimensional hidden state.
- **P3 time load-bearing PASS:** shuffling frame order collapses skill (SPEC AR3 0.92→0.22, LPC 0.77→0.16,
  LPC kNN 0.67→−0.11) → the skill is from temporal evolution, not the static frame distribution.

**Honest nuances (not overclaiming — the auto-verdicts held this run, these refine them):** (1) persistence
is already high and AR/LDS beat it only modestly → most predictability is **inertia** (slow-changing state,
the signature of a physical system with mass) rather than rich dynamics. (2) **kNN did NOT beat linear** →
**no evidence a nonlinear SSM is needed** in this regime; linear dynamics + inertia suffice. (3) the ~0.2
shuffled residual is **static vowel identity**, so total skill ≈ static-id (~0.2) + genuine dynamics (~0.6–0.7).
(4) sustained vowels are near-stationary — the real dynamics test is **transients (consonants/glides), untested**.
**Caveats:** 1 speaker, vowels only, linear+kNN formulas, 10 ms frames, cross-session n=35/35 → directional.

**Product tie-in:** this is the strongest evidence in the whole track for the V2 direction — model speech as a
**state trajectory**, not a static snapshot (converges with F015 "info is temporally localized" and exp03's
trajectory>static result). The next honest step is transients + a latent nonlinear SSM.

### exp10 (2026-07-09): WHAT IS THE HIDDEN STATE? — identify exp09's latent with physical variables
exp09 proved a hidden state exists but left it an abstract PCA latent (defined up to a rotation). This
identifies it by the property that DEFINES a state — a **minimal sufficient statistic** — via parallel
candidate variable-sets under three constraints (order / sufficiency / minimality), cross-session, then
regresses exp09's latent onto physical variables. `exp10_hidden_state.py`, log `…-hiddenstate-…log`.

**A. Order:** position+velocity beat position by only **+0.01–0.02** (formants, LPC) → on sustained vowels
the state is **effectively FIRST-order**, NOT the inertial phase-space I guessed. My 2nd-order lean is
**refuted** (inertia shows up as high persistence, not a need for explicit velocity; a held vowel's velocity≈0).

**B. Content** (predict next spectral frame; ceiling = full-history 0.91):

| candidate state | skill | % ceiling |
|---|---|---|
| SOURCE [F0,loudness] | 0.60 | 65% |
| FILTER formants | 0.14 | 15% |
| FILTER LPC(12) | 0.32 | 36% |
| FILTER+SOURCE (formant+F0+E) | 0.69 | 75% |
| FILTER+SOURCE (LPC+F0+E) | 0.77 | 85% |

Both necessary & complementary: filter adds ~0.17 on top of source (0.60→0.77); source adds hugely over
filter-only. **Honest:** source wins solo largely via **loudness/energy** (strongly autocorrelated, sets
spectrum level) — not pitch being the main identity variable.

**C. Sufficiency:** history depth 0/1/2 = 0.89/0.91/0.91 → current frame ~Markov-sufficient (short memory).

**D. Identification:** physical {formants,F0,energy} explain **R²=0.69** of the 8-dim latent (0.72 +velocity)
→ ~70% of the hidden state IS a rotation of {tract resonances + pitch + loudness}; ~30% residual (finer
spectral detail / tracking noise).

**ANSWER:** the hidden state = the **speech-production configuration** = glottal **SOURCE** (F0 + loudness)
⊕ vocal-tract **FILTER** (resonances/geometry = formants, set by tongue/jaw/lips). Compact set predicts
evolution to ~85% of ceiling, explains ~70% of the abstract latent; **low-dimensional** (~5–8, exp09) and
**~1st-order** on vowels. **Product point:** the identity-bearing part of the state is the FILTER (geometry);
SOURCE (F0/loudness) is the nuisance — why V2 found formants carry identity & pitch/level are MFCC's noise.
**Limits:** 1 speaker, vowels (transients/consonants untested — where 2nd-order could still matter), linear,
10ms frames, F0/formant tracking noise, cross-session n=35/35 → directional; "identity"=min-sufficient-stat,
not direct articulator measurement (EMA/MRI).

### exp11 (2026-07-09): HOW MANY STATE VARIABLES, REALLY? — model-agnostic active-DOF on transients
Two user corrections drive this: (1) ROTATING-CUBE — a low-dim LINEAR fit = compressibility, NOT physical
DOF (video of a cube → 3 latents ≠ cube has 3 parts); use model-agnostic ATTRACTOR dimension (FNN +
correlation-dim from delay-embedding), validated on KNOWN-DOF synthetic first. (2) "1 speaker is irrelevant"
— AGREED: dynamical structure is a property of the production mechanism, not the speaker set; dropped that
caveat. Requested vehicle: run on TRANSIENT glides (W,Y) vs sustained vowels. `exp11_transient_dynamics.py`,
log `…-transient-…log`.

**Part 0 validation:** τ=1 (naive) COLLAPSES — can't tell known-2 from known-4 DOF (the artifact I'd have
quoted blindly). Proper delay (1/e autocorr lag) recovers the ordering: known-2 → D2 1.2, known-4 → D2 2.6
→ estimator is **ordering-faithful but downward-biased** (reads true-4 as ~2.6), so its output is a biased
ballpark, not an exact count.

**Part 1 — active DOF (validated regime, τ=4):** sustained FNN-dim 3 / D2 2.2; transient FNN-dim 3 / D2 2.6.
→ the **active dynamical DOF of the acoustic observable is LOW, ~2–4**. CRUCIAL FRAMING: this is the rotating-
cube's "3" — DOF of the **observable motion**, NOT the true articulatory/muscular/aerodynamic DOF (far larger,
**not recoverable from a microphone**, intrinsic). **My earlier "5–8 state variables" is RETRACTED** (that was
linear compressibility; PCA-90% here = 3).

**Part 2 — order (refutes my own hypothesis):** velocity gain sustained +0.11, transient +0.04; acceleration
~0 for both. Transients are **NOT** markedly more 2nd-order (sustained showed the larger gain this split =
method noise). Honest: a mild, **regime-independent** 2nd-order component, position-dominated, not 3rd-order.

**Part 3 — filter vs source identity (7-way LOO):** FILTER (formant trajectory) **64%** ≫ SOURCE (F0+energy)
**32%** (chance ~14%) → the **vocal-tract filter carries the letter identity**, incl. wall letters W/Y.

**ANSWER to "how many state variables":** the observable dynamics run on a **low (~2–4) dimensional active
manifold**, measured model-agnostically — but that number is a property of *what the mic exposes*, not a count
of the vocal apparatus (rotating-cube limit); the microscopic physical DOF are intrinsically hidden from sound.
The *content* of the observable state is {source ⊕ filter} (exp10), identity in the filter. **Caveats (speaker
count NOT among them):** 10ms frame rate (fast bursts undersampled), PC1 observable, FNN/D2 downward bias +
finite-data noise, short transient clips.

### exp12 (2026-07-09): PREDICTION != DISCOVERY — a controlled-ground-truth parallel battery
User's decisive critique: exp09-11 solved "predict the next frame" (predictive sufficiency); the QUESTION
is "discover the physical variables" (identifiability). An RNN predicts speech perfectly with no articulator
correspondence -> predictive skill is SILENT on discovery. You can only GRADE discovery where the TRUE
variable is known -> a synthetic world with KNOWN articulators g1,g2 driving formants + a deliberately-
predictable SOURCE nuisance {F0,loudness}; parallel formulas (RAW-32/PCA-2/MAXPRED-2/FORMANT-2/PHYSREG-2
[new inertia-prior formula]/+RFF), scored on TWO axes — PREDICTION (next-frame skill) and DISCOVERY (R² to
true g1,g2), utterance cross-validated. `exp12_prediction_vs_discovery.py`, log `…-discovery2-…log`.

**SUPPORTED (the RNN point, quantified):** RAW-32 pred 0.97 / disc 0.99 (info IS present). But MAXPRED-2
(the latent a predictor learns) predicts **0.91** while recovering only **0.56** of the true articulators —
prediction OVERSTATES discovery. Scaling the predictor with random-Fourier features moves prediction
0.91→0.90 but discovery **0.56→0.56 (zero gain)**. So a high prediction score is NOT evidence of discovery.
'predict speech' ≠ 'discover the physical variables'.

**REFUTED (my own constructive claim):** a physics-structured formant readout recovered the articulators
WORSE, not better — FORMANT-2 disc **0.20 < 0.56** (info-lossy: 2 band-quantized peak freqs discard shape/
amplitude); Part-3 robustness 0.14 < 0.44. The NEW inertia-prior formula PHYSREG-2 (disc 0.55, and 0.02 in
Part 3) did NOT help. So this experiment does NOT license "use physics to DISCOVER the variables."

**DEEPEST + ROBUST:** on REAL speech, DISCOVERY IS UNGRADEABLE — no measured tongue/jaw/airflow to check
against (FORMANT pred on real = 0.20). => NO method, physics or learned, can be VALIDATED as discovering the
physical variables from audio alone; that needs articulatory instruments (EMA/MRI/EGG). Sound alone supports
physical CONSISTENCY + subspace identifiability, never verified articulator RECOVERY. **Net:** the user's
prediction≠discovery thesis is confirmed; my physics-discovery counter-proposal failed; the honest ceiling
is that discovery-from-audio is unfalsifiable without articulatory sensors. Caveats: synthetic world all-
pole/linear-ish with a designed (fair) predictable nuisance; real arm descriptive; ONE angle — causal-
intervention + information-bottleneck are the next parallel tests.

### exp13 (2026-07-09): CAN WE DISCOVER THE HIDDEN STATE, not just predict? — identifiability battery
Follows exp12 (prediction≠discovery). Attacks discovery via IDENTIFIABILITY theory (Comon/Hyvarinen):
prediction is invariant to rotations/mixings of the latent → infinitely many equally-predictive latents →
prediction ALONE cannot single out the true state; discovery needs a structural PRINCIPLE. Parallel formulas
(PCA / PREDICTIVE / ICA=independence / NONSTAT-JD=nonstationarity) on controlled ground truth, scored on
PREDICTION (next-obs R²) vs DISCOVERY (MCC to TRUE sources; k=2: ~0 random, ~0.71 rotation-ambiguous, ~1.0
identified). Ran twice — caught + fixed my own overclaims (single-seed→averaged over 12 mixings; corrected a
false "all ~0.71" narration). `exp13_discover_state.py`, log `…-discoverstate-…log`.

**ANSWER: YES — discovery is possible, but NOT from prediction alone.**
- **Part 1 (obstruction, CLEAN):** every rotation of the true state predicts IDENTICALLY (0.82) while
  discovery runs 1.00 (0°) → 0.71 (45°) → 1.00 (90°=perm). Equal prediction, different discovery ⇒ prediction
  cannot single out the state.
- **Part 4 (causal intervention, CLEAN, gold standard):** an ICA-recovered variable TRACKS do(s_i) at **0.99**
  selectivity vs PCA **0.71** ⇒ recovery is real (responds to intervention on exactly one true variable), not
  relabeling. Together Parts 1+4 establish: discovery beyond prediction is possible via a structural principle
  (independence) + verified by intervention.
- **Part 2/3 (regime battery, HONEST LIMIT):** at k=2 the rotation-ambiguous floor (~0.9 averaged) is too close
  to "identified" (~1.0), so "each principle only in its regime" was NOT cleanly shown — ICA scored high
  everywhere incl. a spurious 0.97 on Gaussian; only NONSTAT-JD was clearly regime-specific (1.00 on nonstat,
  0.72 off-regime). Strong nonlinear mixing degrades linear unmixers. A clean regime battery needs k≥4 + a
  general joint-diagonalizer (not done). All methods ≫ random floor (0.03) ⇒ real structure is recovered.
- **Part 5 (real speech):** principles run (ICA finds non-Gaussian structure, kurtosis −0.89/0.10) but DISCOVERY
  is UNGRADEABLE — no measured tongue/jaw/airflow. Discovery on real audio = recovery under an ASSUMED principle,
  validated only for self-consistency, never against measured truth.

**Bottom line:** discovery ≠ prediction (proven: prediction is rotation-invariant); discovery IS achievable
with the right principle + causal intervention (proven on ground truth); but on real speech it stays
unverifiable without a controllable/measured articulator (intervention or EMA/MRI/EGG) — identifiability theory
says nothing less suffices. Caveats: toy mixing, linear unmixers, k=2, one controlled mechanism, real arm
descriptive.

### exp14 (2026-07-09): CAN I IDENTIFY THE GOVERNING STATE VARIABLES *AND EQUATIONS* FROM THE MIC?
System identification, theory-bounded up front (Ho-Kalman / diffeomorphism ambiguity from exp13):
observations are invariant under z→g(z), so state+equations are identifiable only UP TO A DIFFEOMORPHISM
(a realization, never a unique privileged form); only Koopman spectral rates may be observable-invariant;
and speech is forced+switching, not autonomous. Four separable claims + controls. `exp14_system_id.py`,
log `…-systemid-…log`. (Fixed my own tooling twice: SINDy needed column-normalization + ridge + a degree-3
library — Van der Pol then recovered PERFECTLY (−1 z1 +1.9 z2 −2 z1²z2 vs truth); the damped oscillator
stays ill-conditioned (spiral degeneracy) → SINDy parts are DIRECTIONAL; the answer rests on C & D.)

- **A — state up to diffeomorphism (Takens):** mic-scalar delay-embedding ↔ formant state, per-letter
  bidirectional cross-fit R² = 0.10 / 0.28 → **partial/noise-limited empirically** (formant-tracking noise +
  short clips), but theory guarantees the bijection for the noise-free system → neither description privileged.
- **B — sparse governing law?** an autonomous polynomial ODE in the state explains ~nothing of the state
  derivative (dZ R² = 0.03 at every sparsity level) → **no parsimonious autonomous governing equation**
  (directional given SINDy limits; corroborated by D).
- **C — coordinate-invariance (the killer, SINDy-free):** the DOMINANT relaxation rate (Koopman eigenvalue)
  is **−6.3 / −6.6 / −6.0 /s across formant / LPC / cepstral coords — 4% spread = INVARIANT** (~160 ms
  intrinsic relaxation time). So the intrinsic **RATE is identifiable**, but the equation FORM is coordinate-
  bound → the *governing equations in a privileged form are NOT identifiable* — exactly the diffeomorphism boundary.
- **D — autonomous or forced (SINDy-free):** one-step R² 0.80 (inertia) but **free-running rollout collapses
  to −0.15** with **colored residual (lag-1 autocorr 0.25)** → an **unobserved FORCING input** (motor commands)
  drives the state → no autonomous governing equation exists from the mic alone.

**ANSWER:** NO — not the unique governing variables/equations. From the microphone you can identify a
**realization**: the state *up to a coordinate change* (A), a **predictive** one-step model, and the
**coordinate-invariant intrinsic rate** (C, ~−6/s). You CANNOT get privileged physical variables or their
governing equations, because (1) the diffeomorphism ambiguity makes the equation form coordinate-bound (C),
and (2) speech is a **forced, switching** system whose driving motor input the mic never carries (D). Pinning
a privileged form requires an ADDED principle (physics/sparsity/independence) or measuring the input/articulators
(EMA/MRI/EGG) — you must *assume* structure to name it, not read it off the sound. Caveats: 3-D coord
truncation, 10 ms frames (fast transients undersampled), degree-≤3 library, linear DMD for the invariance
probe, short real clips, no articulatory ground truth (C/D = internal-consistency + theory, not articulator-graded).

### exp15 (2026-07-09): IS THE PHYSICAL STATE RECOVERABLE FROM SOUND *WITH PRIORS*? (astronomer's method)
User's correction (accepted): "unrecoverable from sound" is TOO ABSOLUTE — physics solves inverse problems
(astronomy light→T, CT X-rays→structure, seismology waves→interior) via a FORWARD MODEL + PRIORS + CONSTRAINTS;
without them impossible, with them solvable. exp12-14 ran the inverse WITHOUT priors → hit the diffeomorphism
wall → I mislabeled it "unrecoverable." Here I ADD priors and grade recovery of a KNOWN synthetic tube's
log-area. Priors: (1) forward model = Kelly-Lochbaum lossless tube (log-area→reflection→all-pole spectrum),
(2) non-negativity (log-area), (3) smoothness (2nd-diff penalty), (4) low-dim. `exp15_priors_inverse.py`,
log `…-priors-…log`.

**FINDING — "unrecoverable" RETRACTED; recovery is possible but CONDITIONAL:**
- **The load-bearing prior is the FORWARD MODEL itself** (committing "the tract is a tube"). You can't even
  *define* the physical state without it; with it, the identity-bearing state (resonances) is recovered at
  **corr ~0.9 up to heavy noise** → recovery IS possible (= astronomy's blackbody-law commitment).
- **A regularization prior is NECESSARY on top** (the clean result, Part 2): the *unregularized* forward-model
  fit overfits noise (RMS **0.89**, corr 0.77); adding **smoothness halves the error** (RMS **0.40**, corr 0.82).
  That's the astronomer/CT move; low-dim(4) slightly over-constrained (a too-strong prior can hurt).
- **My framing error, owned:** Part-1 "blind vs MAP" was NOT a priors test — blind Levinson *already* uses the
  forward model + implicit order-regularization, so it ties MAP (both corr 0.99→0.89 under noise; MAP even
  slightly worse at high noise from my fixed-λ LM). The real priors-benefit is Part 2, not Part 1.
- **Honest bounds:** recovery is only APPROXIMATE (resonances to ~50–100 Hz, a real null space; no clean
  low-good/high-bad monotonicity — F3 recovered best this run); a WRONG forward model injects an irreducible
  floor (model-mismatch RMS 0.11→0.35); and on REAL speech the recovered geometry **reproduces the sound**
  (resynth 0.39) but is **NOT vowel-specific** (within/across ratio 0.97) and is **ungradeable vs articulators**
  → solvable-with-priors is proven on SYNTHETIC ground truth, **NOT yet on real speech**.

**CORRECTED CLAIM:** the physical state is recoverable from sound TO THE EXTENT the forward model + priors are
correct — not absolutely impossible (user right), not omniscient, and on real speech not yet demonstrated. The
impossibility is conditional on the assumptions you can justify. Caveats: synthetic all-pole tubes, N=10, 1-D
area, LM inversion, envelope-only match, real arm ungradeable.

### exp16 (2026-07-09): FIND THE SMALLEST PHYSICALLY MEANINGFUL STATE THAT EXPLAINS SPEECH
Synthesis of the track. SMALLEST = nested greedy selection w/ pre-registered stop (marginal cross-session
ΔR²<0.02); PHYSICALLY MEANINGFUL = nameable source-filter variables under the committed forward model (exp15);
EXPLAINS = reconstruct the 32-band log-envelope cross-session (train 105511 / test 122553, vowels+glides).
Candidates {F1,F2,F3,B1,B2,energy,F0}. `exp16_smallest_state.py`, log `…-smallest-…log`. (Caught+corrected a
LEVEL CONFOUND mid-run: the log-envelope includes overall loudness, so greedy on it picks energy first (65%
alone) for a trivial reason; re-ran on the level-removed SHAPE = identity.)

- **Full envelope (incl. loudness):** smallest = {energy, F2, B2} (dim 3, R² 0.74) — energy dominates by
  explaining LEVEL, a large but identity-poor component.
- **Identity SHAPE (level removed):** shape-greedy = {F2, energy, F1, F3} (dim 4, R² 0.45); BUT Part 4 shows
  energy adds ~0 to letter identity → the **minimal IDENTITY state = the 3 FORMANTS {F1,F2,F3}** (F2 primary),
  which gives **51% cross-session 7-way letter ID (chance 14%) — with or without energy, and BEATING the full
  7-var state (46.9%)** (F0/bandwidths are noise). Necessity (drop-one) confirms F2 most necessary.
- **Source vs filter (resolves the confound):** FULL envelope SOURCE 0.65 > FILTER 0.23 (energy=loudness);
  SHAPE FILTER 0.36 > SOURCE 0.17 (formants=identity).
- **Physical-meaning tax:** on SHAPE, physical dim-4 R² 0.45 vs unconstrained PCA 0.80 (tax +0.35) — formants
  cost reconstruction fidelity but win identity. Model-agnostic compressibility of the shape = 8 PCA dims for
  90% (compressibility ≠ physical DOF, exp11).

**ANSWER — KEY DISSOCIATION:** "smallest state that explains speech" splits by which "speech": **loudness →
energy** (1 var, explains most envelope *variance*), **identity/what-was-said → a few FORMANTS {F1,F2,F3}**
(vocal-tract resonances, ~51% cross-session ID), **full waveform → + F0** (periodicity). The variable that
explains the most variance (energy/level) is NOT the identity-bearing one (formants/shape). So the complete
minimal PHYSICAL state = **{~2–3 formants (identity) + energy (loudness) + F0 (periodicity)}**, each doing a
different physical job — a source-filter state, exactly as exp01–15 built toward, with the **formants as the
irreducible identity core.** Bounds: cross-session 1 speaker, vowels+glides only (transients untested),
linear+quadratic map (ordering robust, absolute R² map-dependent), tracking noise, TAU chosen, meaning holds
only under the source-filter model.

### exp17 (2026-07-09): IS THERE A CANONICAL LATENT? — max SIMPLE + STABLE + PHYSICAL among predictive reps
The deepest question, reframed (user): don't recover the true tongue (exp14: only up to a diffeomorphism);
among ALL predictive reps (the equivalence class), does simplicity+stability+physical-consistency select a
canonical one? Equivalence class = rotations of whitened spectral PCA (dim 4), cross-session real data.
`exp17_canonical.py`, log `…-canonical-…log`. (Fixed a session-picker bug — it grabbed singleton y-sessions →
nan stability — and a weak PHYS metric → one-to-one axis↔physvar assignment.)

**Conceptual crux (which criteria can break the symmetry):**
- **(0) DECISIVE:** PREDICTION, SET-STABILITY (cross-session 1-NN 0.41), and DYNAMICS-simplicity are **exactly
  rotation-invariant (std 0.0000)** → prediction + stability + dynamics **alone CANNOT** define a canonical
  rep; the diffeomorphism freedom survives them entirely. You *must* add a symmetry-breaking prior.
- **(1)** physical-consistency, independence (ICA), and axis-wise stability **DO vary** across the class → they
  can select.
- **(2) A JOINT OPTIMUM EXISTS:** the three selectors **positively co-vary** across the class — corr(PHYS,INDEP)
  +0.13, corr(PHYS,AXIS-STAB) +0.30, corr(INDEP,AXIS-STAB) +0.44 → a rep that is more physical also tends more
  stable and more independent; they **agree, not conflict**. But correlations are **moderate → the optimum is
  broad/soft**, not a sharp unique normal form.
- **(3) It leans PHYSICAL, partially:** unsupervised independence (ICA) surfaces an **F2 axis (0.65) and an
  energy axis (0.66)** without labels — source-filter structure emerging — but **F3 does not emerge**, one axis
  is a redundant energy, and ICA sits at only the **56th percentile** on aggregate physicality. (My physical-
  alignment heuristic 0.514 was suboptimal — random rotations beat it at 0.624 — so no clean "ceiling".)

**ANSWER:** the reframing is right and its core is proven. A maximally-simple-stable-physical representation is
a **well-posed target** — a coherent joint optimum exists (the three biases agree) — and it **cannot** be found
by prediction/stability/dynamics alone (rotation-blind; the key structural result). It **leans toward the
source-filter representation** (F2 + energy emerge unsupervised), but at this scale the optimum is **soft/broad
and only partially physical (F3 missing)**, not a unique canonical normal form. So: stop chasing the true tongue
(unrecoverable); **SELECTING** a canonical rep by simplicity+stability+physics is the productive successor, and
it points at the source-filter state — softly. Bounds: equivalence class restricted to LINEAR rotations
(nonlinear warps may re-open freedom), D=4, vowels+glides, 1 speaker cross-session (structural Q), envelope-only,
formant-tracking-defined physical axes; graded by internal geometry, NOT articulator recovery (still ungradeable).

### exp18 (2026-07-09): CAN WE CHOOSE ONE REPRESENTATION AMONG MANY EQUIVALENT ONES?
The payoff of exp17. "Choose one" = the selection objective has a UNIQUE, REPRODUCIBLE maximizer: optimize it
from many random starts and they converge to the SAME rep (up to trivial permutation+sign). Falsifiable control:
the SAME optimizer on a rotation-INVARIANT objective (prediction) must NOT converge. Equivalence class = SO(4)
rotations of whitened spectral PCA; objective = z-scored (physical + independence + axis-stability); optimizer =
many-restart hill-climb; agreement = perm/sign-invariant matched-corr. `exp18_choose_one.py`, log `…-chooseone-…log`.

**ANSWER: SOFT YES — choosable only by committing to a symmetry-breaking criterion; at this scale a broad
canonical family, not a sharp unique point.**
- **DECISIVE (clean half):** the prediction objective is EXACTLY flat (std 0.0000) and its "chosen" reps sit at
  0.77 = the random floor 0.75 → a gauge-invariant criterion **provably cannot choose**. "Just predict / be
  stable" can never select a representation.
- **POSITIVE but SOFT:** the symmetry-breaking objective is non-flat (J std 0.45), converges to agreement **0.88
  > floor 0.75**, weight-robust **0.81**, cross-session **0.79** → a canonical choice EXISTS. BUT **min-agreement
  0.71 < floor** → residual multimodality (a few distinct optima), and the **D=4 matched-corr floor (0.75)**
  compresses the signal → convergence is weak/soft.
- **Chosen rep leans source-filter partially:** F2 (0.68) and energy (0.88) picked cleanly; F1 split across two
  axes, F3 absent — consistent with exp17's soft, partially-physical optimum.

**WHY (the mechanism, the valid reasoning):** predictive equivalence is an orthogonal-rotation **GAUGE FREEDOM**;
you fix the gauge by adding a criterion that is **not** rotation-invariant (physics + independence + disentangled
stability), exactly as a gauge-fixing condition selects one field configuration among physically-equivalent ones.
Prediction is gauge-invariant → it can't. **So choosing is possible iff you commit to a symmetry-breaking
(gauge-fixing) criterion — the criterion IS the choice.** Bounds: linear rotation gauge (nonlinear warps may
re-open freedom); D=4 high metric floor limits resolution; hill-climb approximate (residual local optima); 1
speaker cross-session; envelope-only; formant-tracking-defined physical axes. Well-defined + reproducible +
not-a-weight-artifact, but SOFT, not a proven unique global normal form at this scale.

### exp19 (2026-07-09): STABLE PHYSICS INVERSION WITHOUT UNIFORM SAMPLING? (wave-eq tube + event-driven)
Physics-level form of the foundation critique. Reframing tested: uniform Nyquist is needed to reconstruct a
bandlimited SIGNAL; but a physics forward operator fits N tube PARAMETERS, shifting the requirement to ">= N
informative constraints on the state" — so the uniform grid should be unnecessary. Forward = lossless
Kelly-Lochbaum tube (reflection coeffs from area ratios → all-pole H(z) = the 1-D wave-eq tube solution).
Known tube → recovery exactly gradeable. `exp19_eventdriven_inverse.py`, log `…-eventdriven-…log`. (Fixed a
smoothness-matrix shape bug; scipy absent → fast pure-numpy IIR, 13s foreground.)

**ANSWER: YES — decisively, and event-driven even OUTPERFORMS uniform.**
- **(0) validated:** dense noiseless recovery RMS 0.014, corr 1.00, cond 19.
- **(1) STABLE:** at uniform K=120, cond ~12–20 (well-conditioned), area RMS 0.10→0.20 and corr 0.98→0.94 as
  noise 0→0.10 — degrades gracefully (H1).
- **(2) non-uniform inverts stably — and BETTER (matched budget K=120):** noiseless area RMS **uniform 0.116,
  event-driven 0.047, random 0.056**; the ranking holds under noise. Non-uniform is not merely adequate, it
  BEATS the uniform grid — because uniform wastes samples in the quiet decayed tail (H2 + H3).
- **(3) sample efficiency — event-driven wins at every K:** e.g. K=16 uniform **3.87** vs event **0.65** (~6×),
  K=24 1.01 vs 0.51, K=40 0.55 vs 0.32. Both recover far below the ~600-sample uniform-Nyquist count (we fit 8
  params, not the signal). Uniform is even non-monotone at tiny K (grid aliasing against the pitch period) —
  event-driven avoids it.
- **(4) honest limits:** uniform SUB-Nyquist near the DOF floor degrades (K=12 corr 0.15 fails, K=20 corr 0.78
  partial) → still need ≥ a few×N informative samples; MODEL MISMATCH floor grows (lossy tube, lossless model:
  RMS 0.12→0.35); REAL vowel is ungradeable vs articulators (resynth self-consistency only, uniform 0.251 ≈
  event 0.256).

**WHY (the reasoning):** a committed forward operator changes capture from "reconstruct the bandlimited SIGNAL
(needs uniform Nyquist)" to "constrain N STATE parameters (needs ≥N informative samples, placed anywhere)."
So the uniform grid is not required; event-driven / level-crossing capture, which places samples where the
wave MOVES (onsets/transitions = formant info), is stable and more efficient. This validates the foundation
critique PARTLY: uniform Nyquist + quantization is a real signal-reconstruction loss, but it is NOT the binding
constraint for physical-STATE recovery. Bounds: recovery is CONDITIONAL on forward-model fidelity (mismatch
floor), APPROXIMATE, needs ≥N informative samples; lossless 1-D tube N=8, single source, discrete fine-grid
stand-in for continuous time, LM optimizer; real-speech tube recovery stays ungradeable.

### exp20 (2026-07-09): WHAT INVARIANT QUANTITIES SURVIVE DIFFEOMORPHISMS AND DISCRETIZATION?
Theoretical capstone: which quantities are unchanged under BOTH smooth coordinate warps (diffeomorphisms, the
exp14 gauge freedom) AND discretization (subsampling + quantization, the foundation critique). Candidates scored
by coefficient-of-variation across transforms (CV~0 = invariant); validated on a KNOWN linear system (exact
eigenvalues) then real speech. Subtlety tested: Koopman eigenvalues are diffeo-invariant IN THEORY but PLAIN DMD
on warped coords does NOT show it (trap) — only Hankel/delay-DMD reveals it. `exp20_invariants.py`, log
`…-invariants-…log`. (Corrected two of my own predictions after reading the numbers.)

**SURVIVE DIFFEOMORPHISM (CV vs control band ~0.21):**
- **Koopman FREQUENCY: CV 0.001** (essentially exact) — these are the wave's resonances/formants = the "wave
  invariants". **Correlation (attractor) DIMENSION: CV 0.009** (topological). **Koopman decay RATE: CV 0.082.**
- **NOT invariant:** plain-DMD eigenvalues (CV 0.215) and **energy/variance (CV 0.221)** = controls, vary as
  required → raw spectrum & signal energy are coordinate/gauge-dependent. **SYSTEM ORDER also NOT (CV 0.273)** —
  a *nonlinear* observable of a linear system adds **harmonic** modes, so mode-count grows (I predicted invariant;
  **retracted**). **Mutual information only weakly** (CV 0.163, near the control band; invertible-map-invariant in
  principle but observable/estimator-sensitive under mixing warps).

**SURVIVE DISCRETIZATION:** Koopman freq/rate survive subsampling (to Nyquist) and hold to **~4 bits, then
collapse at 1–2 bits** (freq→0); **mutual information degrades MONOTONICALLY as bits drop** (16→0.28, 2→0.11,
1→0.09) = the data-processing inequality — the precise, quantified sense in which quantization is lossy;
correlation-dim collapses only at 1 bit but **drifts up under subsampling**.

**ENERGY CONSERVATION:** a PHYSICAL invariant of the wave equation (pre-observation), but the observed signal's
variance is NOT a diffeo-invariant (control varied) → energy is conserved in the physics, not in the coordinates
of the captured signal.

**ANSWER:** the quantity that survives **both** a coordinate change and discretization is the **KOOPMAN SPECTRUM
— its resonant frequencies (≈ formants = the wave resonances) and decay rates — robust down to a few bits — plus
the topological correlation dimension.** These are the transferable, capture-agnostic handles on speech; amplitude,
energy, mode-count and raw linear-fit spectra are gauge/observable artifacts. Bounds: linear ground-truth (Koopman
exact there; nonlinear needs a richer dictionary — Hankel embedding is the revealer, plain-DMD the trap);
componentwise+mild-mixing diffeos (not the full group); corr-dim/MI estimator-noisy; real speech only PARTIALLY
confirms (formant≈LPC rate +0.056 but cepstral 0, positive rates = short-clip artifact); quantization on the
feature, not the raw waveform.

### exp21 (2026-07-09): MINIMAL EMBEDDING DIMENSION ON THE RAW WAVE — does it match ~2-4 active DOF?
FNN (Kennel) + Grassberger-Procaccia D2 on the RAW sample-rate PCM (vs exp11's slow spectral observable),
estimators validated on known systems first (exp11 lesson). Plus: do alternative mappings (non-uniform,
physics-informed) recover a better low-D foundation than uniform-PCM embedding. `exp21_embedding_dim.py`,
log `…-embeddim-…log`. (Fixed my GP scaling-region bug — it over-read Lorenz 3.6 → now 1.97 — and my
prediction: I expected raw to be HIGH-D/noise-inflated; it came out LOW-D. Corrected.)

**Validated:** Lorenz D2 1.97 (true 2.05), limit cycle 1.05, torus 2.27, FNN min-dims 3/2/3; noise now cleanly
inflates D2 (2.2→3.4).

**ANSWER — PARTIAL, and reframed by timescale:**
- **Raw vowel wave: FNN minimal embedding dim = 3** (numerically WITHIN 2-4) **but correlation dim D2 ≈ 1.05**
  → the sustained vowel is a **(quasi-)periodic LIMIT CYCLE**, intrinsic dim ~1, BELOW 2-4. Embed-dim 3 is just
  Takens-unfolding of a 1-D orbit (~2·1+1) — a **coincidental** numerical match to 2-4, NOT 3 articulatory DOF.
  (NOT noise-inflated — raw is a clean low-D orbit; opposite of my pre-registered guess.)
- **The ~2-4 active DOF live in the SLOW physics-informed mapping:** the FORMANT/GESTURE manifold has **D2 ≈ 1.96**
  (~2, low end of 2-4); the LPC residual (source) D2 ≈ 2.43. So raw-wave dimension and "active DOF" are DIFFERENT
  quantities at DIFFERENT timescales — exp11's 2-4 was the slow gesture, not the fast wave.
- **Better foundations (the 2nd question): YES.** (a) event-driven/non-uniform sampling reads the same low-D
  attractor (uniform 1.10, event 1.48 — both low; the grid is a convenience, not the foundation; exp19). (b) a
  physics-informed source-filter/gesture mapping recovers the meaningful ~2 DOF that uniform-PCM embedding
  obscures.
- **Foundation critique SUPPORTED but reframed:** the loss is NOT "noise inflates raw to high-D" (raw is a clean
  limit cycle ~1); it's that uniform-PCM delay-embedding + the raw observable measure the WRONG (fast, periodic)
  structure — the sampling+**observable** choice, not bit-loss, is what obscures the articulatory DOF. Map to the
  physical slow state (or sample event-driven). Bounds: estimators validated but noise/length-sensitive on short
  clips; 1 speaker; gesture manifold = static point-cloud dim (proxy for active DOF); LPC-residual imperfect source.

### exp22 (2026-07-09): IS THE CANONICAL REPRESENTATION SELECTOR-RELATIVE? (the user's decisive critique)
User's remaining-error catch: exp17/18's "simplicity+stability+physics selects THE canonical rep" smuggles in
that THOSE criteria are privileged — they're CHOSEN. Another scientist (min-energy / sparse-dynamics /
min-curvature / max-robustness / Bayesian evidence / varimax) gets a DIFFERENT "canonical" rep. Nature gives
observations; the selector is imposed. Tested as falsifiable: run MANY selectors over the SO(4) rotation gauge
and measure agreement + winner. `exp22_selector_relativity.py`, log `…-selector-…log`. (First run over-read a
single ICA-separable synthetic where independence won 1.00; IMPROVED to two contrasting worlds so the winner
must flip.)

**ANSWER: the user is RIGHT — canonicality is selector-relative. Two independent proofs:**
- **Synthetic winner FLIPS across worlds (MCC-to-known-truth):** World-INDEP (independent non-Gaussian sources)
  is won by **INDEPENDENCE (1.00)**; World-DYNAMICS (Gaussian sources, equal variance, distinguished only by AR
  time-constants) is won by **BAYES-EVID (0.99)** while INDEPENDENCE drops to **0.88** (it can't split Gaussians)
  and the whole ranking reshuffles. → No selector is universally privileged; the "right" one is whichever matches
  the *unknown* truth structure, which observations do not reveal.
- **Real speech: selectors DISAGREE at the floor.** Pairwise agreement of the 9 selectors' chosen reps = **0.77
  = the random-rotation floor (0.77)** — they pick essentially *unrelated* representations; only PHYSICAL (0.70)
  and varimax/sparse-dyn (0.58–0.60) align with the formant axes; independence 0.49, Bayes 0.44.

**Corrected conclusion (supersedes exp17/18):** my "simplicity+stability+physics selects THE canonical rep" was
WRONG as stated — it selects *A* rep under *that* imposed prior. (1) prediction/stability are gauge-blind, select
nothing (exp18, still true); (2) many symmetry-breaking selectors exist, they disagree, and which one "wins"
depends on the unknown truth (this exp); (3) picking one = committing to a prior/goal. There is **no
observation-only canonical representation**; canonicality needs an EXTERNAL standard (match the physical
articulators) that observations can't supply (exp12/14 ungradeable) — so even that is a committed choice (which
sensor / which physics = "truth"). **For NEXA we CHOOSE the source-filter physical standard for interpretability
+ transfer + data-efficiency — an engineering justification we OWN, not a claim that nature privileges it.**
Bounds: SO(4) linear gauge, hill-climb (approx optima), D=4, two specific synthetic worlds, noisy formant axes,
selector defs reasonable but not unique.

### exp23 (2026-07-09): FIND THE REPRESENTATION IN WHICH THE GOVERNING EQUATIONS BECOME SIMPLEST
The thread's resolution (user's astronomy argument): exp22 proved observation-side selectors are arbitrary
(they disagree), so canonicality can't come from optimizing how the DATA looks. Newton's coordinates come from
the frame that makes the EQUATION OF MOTION simplest — a forward-law criterion, not a data-cosmetic one. Tested
on a known modal system (dynamics simplest = DECOUPLED/diagonal operator in the modal frame; equation-complexity
= off-diagonal mass of the one-step operator). `exp23_simplest_equations.py`, log `…-simplesteq-…log`. (Fixed 2
bugs: matrix-norm call; and equal-variance sources so PCA can't trivially solve it.)

**ANSWER: the equation-simplest representation is the MODAL / EIGENBASIS of the dynamics — and it is UNIQUE.**
- **Recovery + uniqueness:** minimizing off-diagonal operator mass from many RANDOM starts converges to
  off-diag ≈ 0, **agreement 0.99 (floor 0.77) → one frame**, **MCC 1.00 to the true modal frame.** Exactly where
  exp22's observation-side selectors disagreed *at* the floor.
- **Refinement (data-forced, not "only equation-simplicity"):** ALL **dynamics-based** criteria converge on the
  law's frame — equation-simplicity **1.00**, min-energy/velocity **0.99** — while **static/distributional** ones
  fail — independence **0.74**, variance **0.70** (~floor). So what finds the canonical frame is *listening to
  the forward law*, not the data's appearance; forward-law-tied criteria AGREE where cosmetic ones don't.
- **The honest residual (dictionary-dependence):** for a nonlinear law (Duffing ẏ=−x−x³−0.1y), the wrong
  (trig) dictionary still fits R²=1.00 but with a **denser** law (4 vs 2 terms). So "simplest" is defined only
  once you FIX the function dictionary — the imposition is **relocated** from an arbitrary selector to the
  **generative-law family** (= positing the physics: Newton posited F=ma; we posit the source-filter/tube law),
  which is far more constrained and physical — NOT eliminated.
- **Real speech (Part 4): honest null** — the frame-rate operator is ≈ persistence (A≈I), diagonal in *every*
  frame, so the off-diagonal metric is degenerate and can't discriminate; not a formant verdict.

**Ties to exp20:** the diagonalizing frame's diagonal entries ARE the Koopman/modal eigenvalues (the
diffeo-invariant). **Whole-arc synthesis:** observations give a predictive equivalence class (exp14) +
gauge-invariant Koopman spectrum (exp20); selectors *within* the class are arbitrary (exp22); the CANONICAL frame
is fixed by the FORWARD LAW — the frame that makes the dynamics simplest (this exp) — which requires committing
to a law family. For NEXA that committed law = the source-filter/tube physics; the representation is canonical
*relative to that posited physics* — the honest, correct place for the choice to live. Bounds: SO(4) orthogonal
gauge (normal operators), linear off-diag metric (nonlinear = dictionary-dependent), hill-climb, D=4, real
operator degenerate on short frame-rate data; validated on the known modal system.

### exp24 (2026-07-09): WHICH COORDINATES MAKE THE EVOLUTION SIMPLEST? — REAL-SPEECH EVIDENCE (fixes exp23)
User: exp23 gave synthetic validation but PUNTED on real speech (degenerate null). THE FIX (why it was
degenerate): exp23 measured off-diag of the one-step operator A, but at 10ms frames A≈I (persistence), and the
IDENTITY is diagonal in EVERY basis → metric saw nothing. The dynamics live in the GENERATOR **L = A − I** (the
restoring-force/Laplacian/Hamiltonian part); strip the identity and the remaining structure is coordinate-
dependent. simplicity = how decoupled/diagonal L is. `exp24_dynamics_simplest.py`, log `…-dynsimplest-…log`.

**ANSWER: the evolution-simplest frame is the generator's eigen/decoupling frame — and on REAL speech it now
EXISTS, is discoverable, and is stable (the missing evidence).**
- **Validated on the user's own examples:** coupled decay → recovers eigenbasis (off-diag 0.33→0.001, MCC 1.00);
  **ring diffusion → the FOURIER basis diagonalizes the generator** (off-diag: pixel 0.33, random 0.29, **Fourier
  0.007**) — the exact "raw pixels impossible → Fourier simple" wave example, measured.
- **REAL speech HAS a dynamics-simplest frame:** generator off-diagonal mass random **0.43**, PCA **0.42**,
  **OPTIMIZED 0.11** — a much more decoupled frame exists. Non-degenerate: Δz is genuinely predictable (full-model
  R²=0.17, modest but real — not exp23's A≈I null).
- **Cross-session STABLE:** the simplest frame found on session A vs session B agrees **0.98** (random floor
  0.77) → a real property of speech dynamics, not fitted noise.
- **Ties the whole thread — FORMANT is the named physics closest to it:** off-diag PCA 0.42, Fourier/DCT 0.48,
  **FORMANT 0.18**, cepstral 0.23, optimized-eigen 0.11. The **source-filter (formant) representation makes
  speech dynamics ~simplest** among named coordinates, near the data-discovered floor — *why formants kept
  winning across exp01–23*. (Honest caveat: nonlinear readouts change info, so this ranks representations, not a
  pure gauge; and Fourier/DCT is worst — "Fourier diagonalizes everything" is false for speech.)
- **Parallel simplicity criteria partly agree:** off-diag ↔ decoupling-cost **0.92** (strong), ↔ non-normality
  0.83, decoupling ↔ non-normality 0.74 (~floor); mean 0.83 > floor 0.77. So "simplest dynamics" is **better-
  posed than exp22's observation-selectors** (which sat *at* the floor) but not razor-unique across every criterion.

**Whole-arc close:** observations → predictive equivalence class (exp14) + gauge-invariant Koopman spectrum
(exp20); observation-selectors within the class are arbitrary (exp22); the CANONICAL frame is the one that
**diagonalizes the evolution** (Newton/Maxwell/QM pattern, exp23) — and it now has real-speech evidence (exp24):
it exists, is cross-session stable, and the formant/source-filter representation sits nearest it. Residual: the
generator is only weakly deterministic on real frame-rate speech (R²0.17); linear orthogonal gauge; nonlinear
laws remain dictionary-dependent (exp23). Bounds: D=4, hill-climb, 1 speaker, noisy formant tracking.

### exp25 (2026-07-09): CAN WE DISCOVER A BETTER COORDINATE SYSTEM THAN SOURCE-FILTER? (user's challenge)
User (correct): prior exps showed source-filter is ONE good rep under chosen assumptions, not THE best — maybe
another predicts as well, has simpler dynamics, is more speaker-invariant, stays interpretable; the old exps
(rotations of one fixed basis) can't rule that out. So: SEARCH learned projections of a RICH multi-view bank
(envelope-PCA8 + formant + cepstral) and let source-filter COMPETE on 4 axes; Pareto verdict.
`exp25_discover_best.py`, log `…-discoverbest-…log`. Search validated on synthetic (found off-diag 0.005 ≤ known 0.009).

**4-axis scores (cross-session; higher=better):**

| candidate | PREDICT | SIMPLE-DYN | STABLE | INTERPRET |
|---|---|---|---|---|
| SOURCE-FILTER | 0.77 | 0.82 | 0.76 | **1.00** |
| PCA(env) | 0.93 | 0.58 | 0.70 | 0.60 |
| LEARNED-DYN | 0.43 | **0.96** | 0.54 | 0.41 |
| **LEARNED-JOINT** | **0.84** | **0.92** | **0.90** | 0.67 |

**ANSWER — the user is RIGHT, with strong evidence:** a discovered representation (**LEARNED-JOINT**) **beats
source-filter on 3 of 4 axes** — PREDICT +0.07, SIMPLE-DYN +0.11, STABLE +0.14 — i.e. it *predicts as well,
has simpler dynamics, and is more cross-session-stable*, exactly the alternative the user hypothesized. Source-
filter wins **only INTERPRET (1.00)** — but that axis is **CIRCULAR** (defined as alignment-to-formants →
source-filter scores 1.00 by construction). **On the 3 objective axes, LEARNED-JOINT DOMINATES source-filter.**
So source-filter is *non-dominated only because of a metric that names itself the winner*; strip it and source-
filter is dominated. We have NOT shown source-filter is uniquely best — a learned rep is measurably better on
the objective axes.

**The genuinely open parts (honest):** (1) **speaker-invariance** — the user's decisive 4th axis — is
**untestable at n=1 speaker** (STABLE is a same-speaker cross-session proxy); the hypothesized better-AND-more-
speaker-invariant rep can be neither confirmed nor refuted here; needs ≥2 speakers. (2) "interpretable" depends
on a chosen physical vocabulary; LEARNED-JOINT is *partially* physical (axes correlate ~0.4–0.6 with energy/F3),
not opaque, but less formant-aligned. (3) only LINEAR projections of a fixed bank explored — nonlinear reps
could dominate further. So: we CAN discover a coordinate system that is simpler-dynamics + predictive + stable
and beats source-filter on those; whether it is *the simplest possible* and truly interpretable + speaker-
invariant is OPEN (needs nonlinear search + multi-speaker + a non-circular interpretability definition). This
closes the arc honestly: source-filter is a strong, interpretable point on a Pareto frontier — not the proven
optimum. Bounds: D=4, approximate search (learned scores are lower bounds), 1 speaker, circular interpret metric.

### exp26 (2026-07-09): CAN WE RECOVER FORMANTS? — a concrete, gradeable capability test
After the abstract arc, a concrete one. No articulatory ground truth on real speech, so: validate on
KNOWN-truth synthetic vowels, then cross-check real speech against external truths (phonetics literature,
reliability, method agreement, noise). `exp26_recover_formants.py`, log `…-formants-…log`.

**ANSWER: YES — F1 and F2 (the identity-bearing pair) ARE recoverable; F3 is less reliable.** Proof chain:
- **(0) synthetic (known formants):** LPC recovers **F1/F2 to ~28 Hz** mean error (well within the ~60–120 Hz
  JND); **F3 to only ~284 Hz** (2 of 5 cases missed F3 by ~700 Hz → unreliable).
- **(1) real speech vs phonetics literature:** recovered F1–F2 vowel space matches the textbook ordering —
  **Spearman F2 = +1.00 (perfect), F1 = +0.90** (E highest F2, I highest F1, O/U low F2). An *external* truth
  the estimator was never fit to.
- **(2) reliability (test-retest):** F2 separates vowels well (between/within spread ratio **1.7**); F1 only
  marginally (**1.2**).
- **(3) method agreement:** two independent estimators (LPC-roots vs cepstral peak-pick) agree strongly on F1
  (**+1.00**) but **weakly on F2 (+0.30)** — the crude peak-pick under-reads F2, so F2's validity rests on
  synthetic + phonetics, not cross-method.
- **(4) noise:** F1/F2 stay near JND to ~20 dB SNR; F3 and very-low-SNR degrade first (expected).

So "recover formants" is a **validated capability for F1/F2** — and unlike the deeper articulatory-state
question (exp12/14: ungradeable), formants **have** external checks (exact synthetic truth + phonetics ordering)
and **pass** them. This is the concrete engineering win underlying the whole physics track: what the microphone
robustly yields is **F1/F2 (the vocal-tract resonances)** — which is exactly why the source-filter/formant
representation kept surfacing across exp01–25. **Bounds:** F1/F2 solid, F3 unreliable; F1 reliability marginal;
absolute Hz is speaker-dependent (graded structure/ordering, not exact Hz); LPC order/bandwidth-gate chosen;
letter-name vowels are diphthongs (nucleus + clip-median used); 1 speaker; faint/creaky frames still miss (the
F004 faint-capture residual).

### exp27 (2026-07-09): DOES UNIFORM NYQUIST MINIMIZE ERROR FOR THE TUBE OPERATOR, OR ONLY BANDLIMITED SIGNAL?
Sharpens exp19 into a DOUBLE DISSOCIATION: same signal / same budgets K / same grid-RMS metric, only the
reconstruction MODEL differs — Task A = bandlimited signal recon (no physics), Task B = forward tube-operator
inversion (fit N params, forward-synthesize). Sampling schemes: uniform / random / event-driven / D-OPTIMAL
(Fisher-information optimal-experimental-design). Known tube → exactly gradeable. `exp27_nyquist_vs_operator.py`,
log `…-nyquistop-…log`. (Fixed a broadband-signal bug: low-passed the signal so Task A is well-posed and the
SAME bandlimited forward model is used for inversion — no train/serve mismatch.)

**ANSWER: uniform Nyquist minimizes error ONLY for bandlimited signal reconstruction, NOT for the tube operator.**
- **TASK A (Shannon's task):** uniform is **perfect (0.0000) at K ≥ DOF** and wins at K < DOF (K=40: 0.119 vs
  0.14–0.18); **D-optimal is the WORST (0.045)** — clustered samples ruin whole-signal reconstruction. Control
  passes: Nyquist is (near-)optimal *for its own task*.
- **TASK B (operator inversion):** **D-optimal beats uniform in ALL 4 budgets (uniform 0/4)** — by ~4× at scarce
  K (K=8: D-opt 0.0018 vs uniform 0.0068); event-driven also beats uniform. Uniform is **not** operator-optimal.
- **Double dissociation (matched budget):** uniform wins A (0.0000) & is not-best at B; D-optimal wins B (0.0015)
  & is terrible at A (0.149). The optimal sampling **depends on the task.**
- Noise: D-optimal generally beats uniform on Task B (1 tie).

**Why:** Nyquist optimizes *signal transport* — equispaced samples best-condition the bandlimited system across
the whole time axis. The tube operator has only N params, and the *informative* samples are where the field is
**sensitive to those parameters** (max Fisher information), which is generally **non-uniform**. So uniform Nyquist
is *task-specific* optimality (bandwidth), not a universal minimum; **for state recovery the optimal capture
maximizes Fisher information about the N parameters** — D-optimal / event-driven, lower error at matched budget,
edge largest at scarce K (near N; shrinks when K≫N). This is the precise, bounded sense in which the "lossy uniform
foundation" critique is right: Nyquist optimizes the *signal*, a physics-informed design optimizes the *operator*.
Bounds: known lossless tube, N=6, M=400 discrete grid, greedy D-optimal (approx), LM inverse, signal bandlimited
by construction (Task-A optimality is for that bandlimit); the double-dissociation claim is validated.

### exp28 (2026-07-09): Jacobian conditioning (sub-Nyquist) + MI decay under quantization (3 quantitative tests)
User asked three concrete measurements. Known-truth synthetic, gradeable. `exp28_condnum_mi.py`, log `…-condmi-…log`.
(Corrected mid-run: my "DPI => MI monotone in bits" framing was wrong — DPI is a SINGLE inequality quant≤full,
NOT monotone-in-bit-depth via a hand-built estimator; and histogram-MI was estimator-biased on near-discrete
low-bit estimates → switched to correlation ρ as the robust primary measure.)

**T1 — condition number of the operator Jacobian J at sub-Nyquist K≈N (cond=σmax/σmin, lower=stabler):**
DECISIVE. At the critically-determined **K=N=6**: **uniform cond ≈ 2.2e5 (catastrophic)**, event ≈ 5.8e4,
**D-optimal ≈ 3.0e3 (~70× better than uniform)**, random ≈ 2.6e4. D-optimal stays ~3e3 flat across K by design;
event beats uniform only at the tightest K (6–7), worse at 8–12. → uniform's ill-conditioning at critical
sampling IS the mechanism behind its larger inversion error (exp19/27); the cure is Fisher-information (D-optimal)
sample placement.

**T2 — recovery of Koopman decay-rate vs raw energy vs bit-depth (ρ = corr to truth):**
Energy is **quantization-robust** (ρ 0.96 → 0.96 → 0.99 from 16→4→2 bit — a coarse aggregate averages out
quant-noise); the **Koopman decay-rate DEGRADES** (ρ 0.93(16b) → 0.95(4b) → 0.79(3b) → **0.24(2b)**) because the
eigenvalue needs waveform *detail* that quantization destroys. So a shape/dynamics quantity loses far more MI
under quantization than an aggregate — the honest information ordering. (MI-bits at ≤2-bit are estimator-noisy;
blips there are the estimator, not the DPI.)

**T3 — data-processing inequality for formant recovery, 4-bit vs 16-bit (RAW waveform):**
DPI single inequality holds (16b ≥ 4b). Formant recovery is near-perfect at 16/8-bit (**ρ 0.99/1.00**), good at
6-bit (0.81/0.83), and **collapses at 4-bit (F1 ρ 0.31, F2 ρ 0.08)** — a cliff between 6 and 4 bits. **Correction:
raw-waveform 4-bit quantization substantially degrades formant recovery** (I retract "substantially recoverable
at 4-bit"); it is *harsher* than the FEATURE-quantization of exp20 (which survived to ~4-bit because it quantized
a feature, not the raw signal). 16→4-bit loses ~0.7 ρ (≈3 bits MI) of formant information.

**Net:** (1) uniform Nyquist is ~70× worse-conditioned than a Fisher-optimal design for operator inversion at
K≈N; (2) aggregates (energy) are quantization-robust while dynamics/resonance quantities are not; (3) the DPI
(quant≤full) holds and raw-waveform 4-bit already cripples formant recovery. Bounds: known lossless tube,
N=6, M=400, AR(2)/LPC estimators, ρ robust / MI-bits approximate, cond(J) local at the true tube.

### exp29 (2026-07-09): does the generator eigenbasis diagonalize independent of the grid, or does aliasing couple modes?
Known 4-D linear system: 2 decaying oscillators f1=5 Hz, f2=15 Hz observed through a fixed orthogonal mixing Q
(the true modal frame). f2 Nyquist=30 Hz; at f_s=20 Hz f2 aliases to 20−15=5=f1 → predicted collision. Measured
off-block (inter-oscillator) coupling mass of the estimated operator in the TRUE frame, uniform vs event-driven,
across f_s. `exp29_aliasing_coupling.py`, log `…-aliasing-…log`. **(My pre-registered "off-block coupling spike
at collision" prediction was REFUTED by the measurement — reporting what actually happened.)**

**ANSWER: the eigenbasis DIAGONALIZES INDEPENDENTLY of the sampling grid. Aliasing does NOT couple modes into
the frame — it folds the eigenVALUES (destroys mode distinguishability), which off-block mass cannot see.**
- **Frame diagonalizes grid-independently:** uniform off-block mass in the true frame = **0.000 at EVERY f_s**
  (100→12 Hz), including the collision, and **stays 0.000 under a noise sweep to σ=0.2**. Because for a linear
  system A=Φ^s is *exactly* block-diagonal in the modal frame for any decimation s — aliasing changes the
  eigenvalues' apparent frequency, not the frame's block structure.
- **Aliasing lives in the eigenVALUES:** recovered f2 folds **15 → 8.8 → collapses onto f1=5.0 Hz at f_s=20**
  (both modes read as a single 5.0 Hz = the collision). The modes become **degenerate/indistinguishable**,
  signalled by the eigenVECTOR condition number rising **1.0 → 2.1** at collision — *not* by off-block coupling.
- **Off-block mass is the WRONG diagnostic for aliasing** (it doesn't move); the right signatures are
  eigenvalue-folding + eigenvector-conditioning.
- **Event-driven did NOT cleanly rescue** on this test: its off-block stayed low but its recovered frequencies
  were also biased at low rate (dt-aware finite-difference bias) — honest null on "event-driven avoids aliasing."

**Precise verdict:** the eigenbasis (frame) is grid-INVARIANT; a uniform grid does not *couple* modes but it
*collapses their eigenvalues* (folds distinct modes onto one), destroying identifiability at fold-collision
rates. Bounds: known 4-D linear 2-oscillator system, discrete-A (exact for uniform) + dt-aware generator (event),
noise 3e-3 baseline + sweep, level-crossing is one non-uniform scheme; real speech nonlinear — this isolates the
mechanism on a clean linear system where truth is known, and self-corrects my wrong prediction.

### exp30 (2026-07-09): does early discretization inflate the attractor dimension D2 beyond the physical ~2-4 DOF?
Reuses exp21's FIXED Grassberger-Procaccia D2 (proper τ + C-in-[0.02,0.4] scaling region — the bug that
over-read Lorenz 3.6 is fixed), re-validated first. Measures raw-pressure D2 vs formant-manifold D2, and
sweeps quantization vs a matched additive-noise control. `exp30_discretization_D2.py`, log `…-discD2-…log`.
(Pre-registered hedge "quantization staircase may NOT inflate like noise" was REFUTED by the data.)

**ANSWER: YES — coarse early discretization inflates the RAW pressure field's D2 into the 2-4 band as SPURIOUS
degrees of freedom; the physical formant-manifold D2 (~2) is quantization-ROBUST.**
- **Estimator validated:** limit cycle 1.05, torus 2.26, Lorenz 2.08.
- **Raw pressure TRUE D2 ≈ 1.1** at full resolution = a **limit cycle** (sustained vowel is quasi-periodic, 1-D
  orbit) — its true attractor is ~1, well below 2-4.
- **Coarse quantization inflates it:** real raw-wave D2 climbs **1.05 (16-bit) → 2.11 (4-bit) → 3.14 (2-bit)** —
  from the true ~1 up INTO the physical 2-4 band = **spurious dimensionality** (no new physics, just the
  quantization staircase/noise). **My hedge is refuted:** on the clean limit cycle, quantization tracks the
  additive-noise control almost exactly (b=3: quant 1.42 vs noise 1.48; b=2: quant 2.61 vs noise 2.10) →
  quantization inflates D2 *like noise*. (It reaches ~3 at 2-bit, i.e. *into* 2-4, not clearly *beyond* 4 at
  these depths.)
- **Formant manifold D2 ≈ 2.00 and quantization-ROBUST:** 2.02 / 2.01 / 2.06 at 16/8/4-bit — the physical ~2
  DOF survive early discretization intact, while the raw estimate is corrupted by it.

**Implication:** naively estimating D2 on a coarsely-quantized RAW waveform would *falsely* suggest ~2-3 DOF
when the true attractor is ~1 (limit cycle) — early discretization manufactures apparent complexity. The
discretization-robust, physically-meaningful DOF count (~2) lives in the FORMANT (physical) frame, not the raw
signal. So the inflation is a property of the raw-waveform representation under coarse discretization, not of
the physical state. Bounds: GP D2 noise/length-sensitive on short clips (medians, spread); 1 speaker; formant-
manifold is a static point-cloud dim (active-DOF proxy); re-quantization of the stored wave is a proxy for
'early discretization', not the original ADC; estimator validated on the limit cycle per request.

### exp31 (2026-07-09): what quantities are simultaneously recoverable + speaker-stable + predictive + useful?
Scores 9 candidate quantities {F1,F2,F3,energy,F0, logF2/F1, logF3/F2, formant-vector, log-ratio-vector} on
FOUR axes and takes the min (a quantity "wins" only if it is good on ALL FOUR): RECOVER = between-vowel /
within-vowel-frame std (SNR); STABLE = drift under SIMULATED vocal-tract-length scaling (`resample` factors
0.85–1.15) + pitch shift — LOWER=better; PREDICT = cross-session AR(2) one-step R²; USEFUL = cross-session
1-NN letter accuracy (chance 0.14). `exp31_four_criteria.py`, log `…-fourcrit-…log`. Pre-registered
hypothesis (CONFIRMED): speaker-normalized formants (log-formant differences/ratios) are the all-four winner
while raw formants fail speaker-stability and F0/energy fail usefulness.

**ANSWER: the quantities that are simultaneously recoverable + speaker-stable + predictive + useful are the
VOCAL-TRACT RESONANCES in SPEAKER-NORMALIZED form — log-formant DIFFERENCES / ratios (winner logF2/F1).**
- **Composite (min across the 4 normalized axes, high=good on all four):** logF2/F1 **0.43** (winner) >
  log-ratio-vector 0.31 > logF3/F2 0.20 > formant-vector 0.19 > F2 0.13 > F0 0.05 > F1/F3/energy 0.00.
- **logF2/F1** = recover 0.63, **stable 0.90** (drift 0.16), predict 0.43, useful 0.48 — the only quantity
  that is at least moderate on EVERY axis.
- **Raw formants are the MOST useful for recognition (formant-vector useful 0.90, best of all) BUT fail
  speaker-stability** (drift 0.71→normalized stable 0.40) and prediction (0.19) → NOT all-four. Raw F2:
  useful 0.52 but drift 0.49. The log-ratio **cancels the dominant cross-speaker axis (tract length)**:
  drift 0.16 vs raw-formant 0.49–0.71 — trading a little recognition usefulness for speaker-invariance,
  which is exactly what wins the joint (min) criterion.
- **F0 (pitch) and energy (loudness) are recoverable + predictable but USELESS for identity** (useful
  0.18 / 0.16, i.e. ≈ chance 0.14) and speaker-variable → they are the SOURCE nuisances, not identity
  carriers. Energy scores top on stable+predict (1.00/1.00) yet min-collapses to 0 on useful — the four-way
  min correctly rejects "stable+predictable but meaningless".
- **Unifies the whole track:** formants carry identity (recover+useful, exp01/26), evolve lawfully
  (predict, exp09/24), and their RATIOS remove tract length → the single representation that satisfies all
  four is the speaker-normalized filter. This is the physics under ASR's vocal-tract-length normalization.

**Bounds (critical):** "speaker-stable" is tested by SIMULATED tract-length scaling + pitch shift on ONE
speaker — a strong PROXY (tract length is the dominant cross-speaker formant axis, Peterson–Barney) but NOT
real multi-speaker data. Real invariance across different tracts/ages/dialects is UNTESTED and requires
≥2 speakers. F3 unreliable (exp26); recognition is cross-session on 1 speaker. The robust result is the
ORDERING: ratios > raw formants > pitch/energy on the joint criterion.

### exp32 (2026-07-09): which recoverable quantities UNIQUELY IDENTIFY sounds ACROSS SPEAKERS?
exp31 measured a stability *proxy* (drift); this runs the actual cross-speaker TASK: hold out speakers
whose vocal-tract length was NEVER in training and test which quantity still identifies the SOUND.
Speakers are SIMULATED at the feature level — tract-length scale α (F ∝ 1/L, the dominant cross-speaker
axis, Peterson–Barney) + pitch β + a controlled per-formant NON-uniform warp η + loudness. `exp32_crossspeaker_id.py`,
log `…-crossspeaker-…log`. **First run FAILED my prediction and told me why:** at α = ±20% raw formants did
NOT collapse (raw≈ratios) because the 7 sound classes are separated by *more* than 20% in formant space —
I had under-stressed the axis. Real tracts vary up to ~2× (man→child), so I widened to a realistic spread
(train adult band, test UNSEEN child-short + large tracts) and reran. That is the honest fix, not a rescue.

**ANSWER: the quantities that uniquely identify sounds across speakers are the VOCAL-TRACT RESONANCES in
SPEAKER-NORMALIZED form — log-formant DIFFERENCES / ratios (F2/F1, F3/F2).**
- **Dissociation (Part 1, pure uniform scaling):** RAW formants WITHIN-speaker 0.50 → CROSS-speaker (unseen
  tract) **0.32** (drop 0.18, falling toward chance 0.14) — they identify the sound only for a *known* tract.
  RATIOS **0.39 → 0.39** (drop 0.00) and now *beat* raw cross-speaker. (The 0.00 is analytic under pure
  uniform scaling — which is exactly why the claim does NOT rest on it; see Parts 2–3.)
- **Non-uniform (Part 2, η 0→.15):** ratios 0.39→0.27 vs raw 0.32→0.22 — ratios lead at nearly every η
  (tie at η=.10), so the edge is NOT purely analytic; it survives realistic non-uniform speaker variation.
  (Part 2 is the noisiest leg — small n, one random speaker draw per η.)
- **Separability (Part 3, η=.10):** ratios between/within **1.58** (logF3/F2 1.80) vs raw **1.11**, F0 1.07,
  energy 1.17 — ratios vary with the SOUND, not the SPEAKER.
- **Source nuisances (Part 1):** F0 (pitch) 0.15 and energy (loudness) 0.19 cross-speaker ≈ chance 0.14 →
  they carry NO cross-speaker sound identity.
- **Real anchor (Part 4, cross-SESSION = real intra-speaker variation):** raw 0.55 = ratios 0.55 (tie) —
  CORRECT and consistent: within one speaker the tract is constant, so there is nothing for the ratio to
  cancel and raw formants are fine. The ratio's value appears only ACROSS tracts.

**Bounds (critical):** speakers are SIMULATED (feature-level tract-length + non-uniform warp + pitch),
grounded in the dominant cross-speaker axis with controlled non-uniformity — NOT real recorded speakers
(no coarticulation, dialect, age-nonlinearity, or temporal/dynamic differences). Part 4 is real but
INTRA-speaker. Absolute accuracies are modest (noisy diphthong formant tracking, small n) → the ROBUST
result is the ORDERING and the mechanism (ratios cancel tract length; raw formants don't; pitch/energy carry
no identity), NOT the absolute numbers. The magnitude on real inter-speaker data REQUIRES a ≥2-speaker corpus.

### exp33 (2026-07-09): does an INVARIANT representation P exist? (same letter->same P across ALL nuisances)
The frontier question ("100 people say A"): is there a recoverable P with same-letter->same-P /
different-letter->different-P even as pitch, loudness, mic, speaker, speed all change? Honest nuisance
split: pitch/loudness/speed/session are REAL in the captures (styles + 2 days); SPEAKER (tract-length
resample) and MIC (smooth channel coloring on the waveform) are SIMULATED (flagged). New vs exp31/32:
all nuisances applied AT ONCE + a mic/channel axis + held-out UNSEEN speaker+mic+session together.
`exp33_invariant_representation.py`, log `…-invariant-…log`.

**ANSWER: a representation with the right invariance STRUCTURE exists and is recoverable from audio — the
FORMANT-SHAPE = log-formant differences (speaker-normalized vocal-tract resonances) — but it is PARTIAL,
not a solved recognizer.**
- **Mechanism (Part 1) validated:** tract-length 0.80 moves raw F2 2141→1771 Hz but shape logF2/F1
  1.864→1.900 (resists); a simulated mic moves the spectrum (L2 2.08) but barely moves the shape
  (1.864→1.869) — smooth channel coloring shifts amplitudes, not formant peak *locations*.
- **Real nuisances only (Part 2 — strongest, all-real leg):** FORMANT-SHAPE separability **1.61** (best),
  cross-session id **0.55** (ties raw); naive rich SPECTRUM sep 1.16 / id 0.45 (richness ≠ invariance);
  F0 0.18, energy 0.16 ≈ chance 0.14 → pitch/loudness carry no letter identity.
- **Compound, held out unseen speaker+mic+session (Part 3):** FORMANT-SHAPE **0.33** (best, ~2.3× chance);
  RAW formants **collapse 0.55→0.19** (≈ chance) once the tract is unseen; naive SPECTRUM degrades to 0.29;
  F0 0.17, energy 0.16 ≈ chance. So under the full simultaneous nuisance stack, the speaker-normalized
  formant shape is the most invariant recoverable quantity.

**Honest reading:** the decisive signals are (a) raw formants COLLAPSE on unseen tracts while shape holds,
and (b) pitch/energy at chance everywhere. The shape-vs-spectrum compound margin (0.33 vs 0.29) is modest
and n is small — suggestive, not decisive. Absolute ids are low (noisy diphthong formant tracking, 7
confusable letters incl. W/Y). **Bounds (decisive for any paradigm claim): SPEAKER + MIC are SIMULATED
(tract-length + smooth coloring), NOT real recorded people/microphones — real speakers add coarticulation,
dialect, age nonlinearities, dynamics; a real mic adds noise/nonlinearity beyond smooth coloring.** The
genuine step toward a new recognition paradigm = the SAME test on a real ≥2-speaker, ≥2-microphone corpus
(the literal "100 people saying A"). The invariance *structure* is demonstrated; the *magnitude on real
inter-speaker/inter-mic data* is the standing frontier.

### exp34 (2026-07-11): tube inversion (N=6-8) — does uniform Nyquist MINIMIZE ‖Â−A‖ or MAXIMIZE cond(J)?
Controlled known-tube round trip: Kelly-Lochbaum lossless tube, log-area params → reflection → all-pole
impulse response s[n] (forward wave-eq operator), J[n,j]=∂s/∂logA_j; sampling schemes UNIFORM / RANDOM /
EVENT / D-OPTIMAL (greedy argmax logdet(JᵀJ)); LM inversion → ‖Â−A‖. `exp34_tube_inversion_sampling.py`,
log `…-tubeinv-…log`. **Caught + fixed my own error (Part-0 validation FAILED at 0.64):** log-areas have a
GAUGE freedom — scaling ALL areas by a constant gives identical reflection coeffs → identical signal, so J
has an all-ones null direction. Fixed by measuring error gauge-removed (mean-centered log-areas = tube
SHAPE) and computing cond/CRB on the IDENTIFIABLE subspace (drop the gauge singular value); the raw cond
~1e26 in the first run was that gauge null, not sampling. After the fix Part-0 = 0.0000 (‖J·1‖/‖J‖ = 0.0000
confirms the gauge).

**ANSWER: uniform Nyquist does NOT minimize the area error — it MAXIMIZES cond(J) (it is the worst-
conditioned scheme); D-optimal minimizes both. The two halves of the question are ONE quantity via Fisher
information.**
- **Conditioning (Part 1, K=N=7):** uniform cond ≈ **4e16** (effectively singular — equispaced samples land
  in the decayed impulse tail where ∂s/∂logA≈0) vs D-optimal ≈ **4.8** (~1e16× better); event ≈ 8.6. Holds
  N=6,7,8.
- **Area error (Part 2, gauge-removed shape):** D-optimal/event actual LM error **0.007–0.02**; uniform
  **0.28–0.42** (~20–40× worse) at every K and noise. CRB predicts it (uniform CRB ~1e6 = ill-posed;
  D-optimal ~0.01).
- **Fisher info (Part 4):** D-optimal logdet(JᵀJ) = **−6.4 (highest)**, cond 4.8 (lowest), error 0.014
  (lowest); uniform logdet −95 (lowest), cond 4e16 (highest), error 0.325 (highest).
- **Mechanism (Part 3):** corr(log cond, actual error) = **+0.69**, corr(log CRB, actual) = +0.65 → bad
  conditioning CAUSES bad inversion. (raw-magnitude corr(CRB,actual)=+0.02 is a scale artifact — uniform's
  CRB is unbounded ~1e6 while the regularized LM error is bounded ~0.3; the log/rank link holds.)

**Why:** uniform equispacing is optimal for BANDLIMITED SIGNAL reconstruction (its real optimum, exp27), but
a tube has only N parameters whose information concentrates where the field is sensitive (∂s/∂logA large =
onsets/reflections); an equispaced grid wastes measurements in the decayed tail → ill-conditioned J → larger
‖Â−A‖. Minimizing area error = maximizing Fisher info = D-optimal/event placement, NOT the uniform grid.
Consistent with exp19 (event-driven inverts better) and exp28 (uniform ~70× worse cond at K≈N). Bounds:
lossless 1-D tube N=6-8, finite-diff J, LM from near-truth init (isolates conditioning from global non-
convexity), fine grid as continuous-time stand-in, greedy (approx) D-optimal, single glottal impulse; the
ORDERING is the robust result.

### exp35 (2026-07-11): does aliasing COUPLE modes (off-diagonal of L) or only FOLD eigenvalues?
Re-ask of exp29, done failure-informed (per user directive: read the failure pattern first, build new
assumptions, don't brute-force). **The pattern behind my false experiments (F006/F007/F008 + exp29/exp34):
I measure a quantity where my own assumption forces the answer, then read the forced result as a finding.**
exp29's "off-block = 0 in the true modal frame" was exactly that — a TAUTOLOGY (A = Q·blockdiag·Qᵀ for any
sampling rate). New assumptions this time: (a) measure off-block of the DATA-ESTIMATED operator, not the
true one; (b) add the semisimple-vs-defective distinction with a known Jordan contrast; (c) validate the
DMD estimator first + a non-collision null band. Test cases pre-registered as a LeetCode-style spec
(`exp35_aliasing_coupling_testcases.md`) and RUN as live assertions in `exp35_aliasing_coupling.py`
(8 cases, PASS/FAIL). Known 4-D 2-oscillator modal system (f1=5, f2=15 Hz), collision f_s=f1+f2=20.
Log `…-aliascouple-…log`.

**ANSWER: aliasing ONLY FOLDS eigenvalues; it does NOT couple the modes.** All 8 test cases pass (after the
harness caught two of my own measurement bugs — an eig-gap that conflated the single-mode-Nyquist
degeneracy at f_s=30 with the two-mode collision, and an eigenvector-tracking bug; both fixed).
- **TC1 (tautology, labelled):** off-block of the TRUE L in the modal frame = 0 at every f_s — NOT a finding
  (exp29's error).
- **TC2 folding:** at f_s=20 both modes fold onto f_s/4=5 Hz (mode_dist 1.40→0.00).
- **TC3 semisimple:** the collision eigenvalue has nullity(A−λI)=2 (geometric = algebraic mult) ⇒
  SEMISIMPLE, not a defective Jordan block ⇒ the operator gains no coupling term.
- **TC4 — P3 REFUTED (honest):** I predicted κ(V) diverges; it does NOT — κ(V) stays O(1) (true ~1.00
  normal; estimated ~2.5) precisely BECAUSE the collision is semisimple. κ(V) is NOT the aliasing signature;
  it WOULD diverge for a real Jordan coupling (**TC5**, κ≈1e16 — the contrast).
- **TC6/TC7 (the only quantity that moves):** off-block of the DATA-ESTIMATED operator rises 0.002→0.30 at
  collision, ONLY under noise (null control TC7 stays ~0.003) = the recovered FRAME rotating in the
  degenerate eigenspace = an identifiability/estimation effect, not operator coupling.

**So "eigenvector condition vs off-block mass":** both the true off-block (≡0) and κ(V) (~O(1)) are FLAT; the
discriminating quantity is the ESTIMATED off-block (frame recovery). Verdict: aliasing at f_s=f1+f2 folds
eigenvalues (semisimple degeneracy) and destroys the DATA-IDENTIFIABILITY of the mode frame — it does not
add off-diagonal coupling to L. Bounds: known 4-D linear 2-oscillator normal-operator system, DMD
least-squares, small Gaussian noise, single collision; a nonlinear observable could add real coupling
(untested). The semisimple-vs-defective distinction is the robust structural result. (Supersedes exp29's
eigenvalue-folding claim by exposing its tautological off-block measure and adding the estimation-artifact
and defectiveness analyses.)

### exp36 (2026-07-11): does quantization inflate D₂ (raw ~1 → ~2-3 at 4-bit) while formant manifold ~2 stays robust?
Re-ask of exp30, rebuilt per user directive as a ROBUST, no-garbage, runnable assertion suite (LeetCode-style
spec `exp36_quantization_D2_testcases.md` + `exp36_quantization_D2.py`, 19 cases, exits non-zero on any fail).
Reuses exp30's VALIDATED Grassberger–Procaccia estimator verbatim (proper τ + C∈[0.02,0.4] scaling region —
the exp21 fix). Log `…-quantD2-…log`.

**ANSWER: YES — coarse quantization inflates the raw-wave attractor dimension into the 2-3 band as spurious
DOF (noise-like), while the formant-manifold DOF (~2) is quantization-robust. 19/19 test cases pass.**
- **Estimator validated (Group A, guards exp21):** limit cycle 1.06, 2-torus 2.30, Lorenz 1.98, Rössler
  2.02, white noise 5.37; ordering faithful; 6-seed reproducibility std ~0.
- **Raw wave (B):** 16-bit median D₂ = 1.05 = a LIMIT CYCLE (~1; sustained vowel quasi-periodic); 94% of
  clips D₂<1.8 (not a fluke).
- **Inflation (C):** raw D₂ = 1.07(16b) → 1.35(6b) → **2.04(4b)** → **3.06(2b)** — into the ~2-3 band.
  Mechanism: inflates like additive noise (3-bit quant 1.41 ≈ noise 1.43; at the 2-bit extreme both inflate
  but diverge, 2.78 vs 2.13 — asserted honestly, not a staircase collapse).
- **Formant manifold (D):** D₂ = 1.95/1.97/**2.02** at 16/8/4-bit — robust ~2. Raw inflation **+0.98** ≫
  formant inflation **+0.07** (the whole point).
- **Guards (E):** validated estimator beats a naive full-range slope on the limit cycle (E1); half-length
  robust (E2); a COARSE-bit effect — 12-bit ≈ 16-bit (E3).

**Honesty (what the harness forced me to fix — the discipline working):** 4 initial failures. TWO were
garbage/over-strict cases I removed/corrected (a "fixed point + ε noise" that is really a noise-ball, not a
dim-0 attractor; an over-strict torus<Lorenz ordering when both are statistically tied at ~2). TWO were a
real estimator-fragility finding: at 4-bit the formant *values* discretize into near-duplicates → a single
GP subsample can give a degenerate fit → nan (exp30's 2.06 was one lucky draw); fixed by a robust median-
over-subsample cloud estimate. No conclusion was forced. Bounds: 1 speaker; short clips (GP length-sensitive
→ medians + variance checks); formant manifold is a static point-cloud dim (active-DOF proxy, not a
trajectory attractor); re-quantization of the stored wave is a proxy for early ADC, not the original
converter. (Supersedes exp30 as the rigorous, self-validating version of the same result.)

### exp37 (2026-07-11): WHY does event-driven beat uniform at scarce K for operator inverse but lose for bandlimited recon?
Per Rule 16: failure-informed, LeetCode-style test-case spec (`exp37_fisher_placement_testcases.md`, 14 cases)
+ runnable assertion suite (`exp37_fisher_placement.py`, exits non-zero on fail). Reuses exp34's validated
tube machinery + gauge handling. Log `…-fisherplace-…log`.

**ANSWER (14/14 pass): event-driven and uniform optimize the SAME estimator error `σ·√tr((JᵀJ)⁺)`; the
winner is decided by the TIME-CONCENTRATION of the forward map's Fisher information `‖∂y/∂θ(t)‖²`.**
- **Root cause (C1):** tube Fisher info is CONCENTRATED (top-20% of time = 100% of it, at onsets/reflections);
  the bandlimited signal's is ~UNIFORM (top-20% = 20%).
- **Operator (B1,C2):** with concentrated info, samples must go where the info is → event/D-optimal captures
  higher Fisher info (logdet −6.5 vs −128; cond 5 vs 2.6e9) → lower param RMS (0.12 vs uniform 9.4e7 CRB;
  actual-LM 0.15 vs 0.38 at K=8). Uniform wastes scarce samples in the decayed tail → near-singular JᵀJ.
- **Bandlimited (B2,C3):** info uniform in time → error is MAX-GAP-dominated; event clustering leaves a big
  gap (126 vs uniform 23; corr gap→reconRMS +0.64) → uniform (Nyquist, minimizes max gap) wins (0.022 vs
  event 2.8e5).
- **Causal proof (C4):** dialing a bump map's info-concentration FLIPS the winner (narrow/concentrated →
  event; wide/spread → uniform) — it is the map's Fisher-info geometry, not the task label. (The advantage
  *magnitude* is non-monotone due to near-singular CRB spikes; the SIGN flip is the robust result — corrected
  from my "monotone" wording.)
- **Scope (C5,D3):** the edge is largest at K≈N and is a COVERAGE effect — uniform/event CRB ratio 1e8(K=N)
  → ~52-72(K=60) → 1.46(K=140≈M). **My pre-registered "advantage vanishes at K≫N" was REFUTED and corrected
  honestly:** for a highly concentrated map it shrinks in ratio but only closes near full coverage (K→M), not
  merely K≫N. Not a strawman (D1: D-optimal ≈ uniform on recon); gauge handled (D2, exp34).

Bounds: lossless 1-D Kelly–Lochbaum tube N=7, finite-diff J, A-optimal/CRB error (LM-confirmed per exp34),
Fourier/bump bandlimited maps, single glottal impulse, small Gaussian noise; the ordering + mechanism are the
robust results. Unifies exp19/27 (double dissociation), exp28 (cond(J)), exp34 (gauge) into one Fisher-info
principle: **place samples where the estimand's Fisher information lives** — concentrated (operator) →
event/D-optimal; uniform (bandlimited signal) → the uniform grid.

## Evidence (77 vowel clips a/e/i/o/u, 3 sessions, 1 speaker)
Logs: `logs/research-speech-physics-20260709.log`, `logs/research-speech-physics-sharpen-20260709.log`.
Method: pure-numpy LPC (autocorrelation + Levinson–Durbin), pole→formant, autocorrelation pitch,
LOO 1-NN (chance = 20%). Scripts: `exp01_source_filter.py` (A–E first pass), `exp02_sharpen.py`
(corrected C/D/E).

| Test | Claim | Result | Verdict |
|------|-------|--------|---------|
| **A** | A periodic **source** exists | periodicity 0.43–0.86 on **77/77** clips; F0 median **166 Hz** (voice band 80–300); inverse-filtering whitens the spectrum (flatness 0.12 → 0.73) | **confirmed** |
| **B** | The **filter** = formants, differ per sound | e=highest F2 2181, o=lowest F2 1026; per-sound F1/F2 match the *letter-name* phonemes (a=ay,e=ee,i=eye,o=oh,u=you) | **confirmed** |
| **C** | Identity is in the FILTER, not the SOURCE | FILTER: envelope **80.5%**, formants 67.5% ; SOURCE: whitened residual **45.5%**, pitch[F0,voicing] **36.4%** | **confirmed** (clean 80→45 drop) |
| **D** | Source ⊥ Filter | across-vowel/across-pitch spread ratio: F0 **1.09** (not vowel-driven), F1 **1.93**, F2 **1.80** (vowel-driven) | **confirmed** |
| **E** | Model is generative | impulse-train@F0 → measured LPC filter matches its OWN vowel envelope on **60/77 = 78%** (chance 20%), margin +0.25 | **confirmed** |

## Honesty / limitations
- **My exp01 was wrong twice and I corrected it:** (1) I labelled the sounds as cardinal vowels;
  they are English **letter-names = diphthongs** (a=/eɪ/, i=/aɪ/, u=/juː/…), so the formant
  targets differ — once relabelled, B matches. (2) exp01's "decisive" test C leaked identity into
  the source (residual 70%) because I whitened with a *mean* LPC filter and read a coarse spectrum.
  Correct **per-frame** whitening dropped it to 45.5% and the pitch-only descriptor to 36.4% —
  only then is C decisive. The lesson: the source-filter conclusion held, but the first method
  didn't prove it.
- The source residual is **45.5%, not pure 20% chance**: LPC-16 whitening is imperfect and diphthong
  clips leak some F0/tilt/duration cues. The *ranking* (filter ≫ source) is the robust result.
- Single speaker, n=77, within-session LOO leakage possible → confidence **medium**. The core physics
  (source-filter) is textbook-established; this run confirms it *on our data* directionally.

## 7-point (Rule 11)
1. **Log proof?** Yes — two E: logs above, every number reproducible.
2. **Which layer?** Representation/physics (not a production bug) — informs V2 feature choice.
3. **Confidence?** Medium (1 speaker, n=77, LPC/autocorr assumptions; physics itself is settled science).
4. **Assumptions?** All-pole LPC-16 tract model; autocorrelation pitch (octave errors possible, capped fmax=300); letter-names are diphthongs; mean-LPC envelope.
5. **Regression risk?** None — zero production code touched; isolated; new files not pytest-collected.
6. **Dependency?** Frozen `_analyze`/`SR` (read-only) + `eval/v2_raw` captures.
7. **Tradeoff?** None for production. Reinforces the standing V2 finding (formants = the vocal-tract
   filter = where identity lives) — this is *why* formant-5 beat MFCC cross-session in the v2_physics track.

## Why this matters for Nexa (link to V2)
This is the physical reason the [v2_physics](../v2_physics/CHECKPOINT.md) track found formants competitive
with MFCC: **formants ARE the filter, and the filter is where letter identity is created.** Pitch (the
source) is the nuisance variable Nexa should ignore; the whole-clip MFCC mixes source+filter, whereas a
formant representation isolates the identity-bearing filter. It also explains F015/Y-I: sounds that share
the same tract target (same formants) are physically near-identical regardless of the source.
