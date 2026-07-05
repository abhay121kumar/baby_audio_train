# V2 Physics Research — Results log (isolated track; see CHARTER.md)

## EXP-01 — Invariance test (2026-07-05, `logs/research-exp01-20260705.log`)
7 letters (a e i o u w y) × 7 renditions, session 105511. Metric: between-letter / within-letter distance.
| representation | invariance ratio | per-letter within |
|---|---|---|
| MFCC (current, 24d) | 1.247 | a5.7 e4.8 i3.7 o7.0 u6.2 w4.8 y6.6 |
| FORMANT (F1/F2/F3+F2-onset+F2-slope, 5d) | **1.620** | a1.3 e1.6 i1.5 o2.1 u1.9 w2.3 **y3.0** |
- Formant ~30% higher ratio AND tighter per-letter within for ALL 7 letters -> physics representation
  holds letter identity across renditions better than MFCC, beyond just Y/I.
- `y` most rendition-variable even under formants (diphthong/manifold, representation-independent).
- **CONFOUND (honest):** 24d vs 5d — high-dim distance concentration can depress MFCC's ratio partly
  for non-representational reasons. Ratio is only PARTLY dimensionality-robust. The confound-immune
  evidence is the prior cross-session Y/I 1-NN (formant 75% vs MFCC chance = task metric).
- Verdict: 3rd consistent signal for A2 (identity is in the vocal-tract state, not the generic spectrum);
  DIRECTIONAL (n=49, 1 speaker). Not production; evidence for the representation track only.

## EXP-02 — dimensionality control (2026-07-05, `logs/research-exp02-20260705.log`)
Invariance RATIO at controlled dims: MFCC-24d 1.247 · MFCC-10d 1.201 · MFCC-5d 1.344 · **MFCC-2d 1.673** ·
FORMANT-5d 1.620. Formant-5d > MFCC-5d (prediction held) BUT MFCC-2d > formant-5d -> **the ratio metric is
DIMENSIONALITY-CONFOUNDED (rewards compression). RETRACTED as a cross-dim headline.** Keep only equal-dim
comparisons + task metrics.

## EXP-03 — confound-immune task metric (2026-07-05, `logs/research-exp03-20260705.log`) ** the real result **
LOO 1-NN 7-letter classification (chance 14.3%), PCA fit on training rows only (no leakage):
| representation | accuracy |
|---|---|
| MFCC 24d (full) | 59.2% |
| MFCC 5d (PCA) | 44.9% |
| **FORMANT 5d (physics)** | **65.3%** |
- At MATCHED 5d, formant beats MFCC (65.3 vs 44.9); formant-5d even beats FULL MFCC-24d (59.2) with 1/5 the
  dims. Compression cannot game a task metric -> this is the clean evidence. **A1 (MFCC is the right basis)
  is now genuinely dented; A2 (identity is in the vocal-tract physics) SUPPORTED on a confound-immune test.**
- CAVEAT: single-session within-LOO leakage inflates BOTH equally (absolute 65% is not the field number);
  the COMPARISON is the result. Clean cross-session multi-letter test = the data dependency below.

## REFRAME (advisor, adopted) — V2 = a REPRESENTATION-DISCOVERY BENCH, not "a formant recognizer"
`research/v2_physics/bench.py`: PCM -> representation fn (raw->vector) -> same evaluators. A challenger =
one function. Claims held to evidence: "formant features preserved more discriminative info ON THIS DATA"
(NOT "identity is physics"); "formants earned Round 2" (NOT "formants = V2"). Added the advisor's
STABILITY metric (how little a letter's vector moves under rendition; lower=better; z-scored, scale-free).

## BENCH v1 (2026-07-05, `logs/research-bench-20260705.log`, session 105511, chance 14.3%)
| representation | dim | acc(native) | acc@5d | stability |
|---|---|---|---|---|
| MFCC-24 (baseline) | 24 | 59.2% | 44.9% | 5.54 |
| FORMANT-5 (challenger#1) | 5 | **65.3%** | **65.3%** | **1.95** |
| LPC-8 (challenger#2) | 8 | 40.8% | 30.6% | 3.07 |
- **Framework earned its keep on first run: LPC-8 REFUTED** (raw LPC coeffs worse than MFCC) -> the win is
  specifically the RESONANCE-FREQUENCY (formant) representation, NOT "physics/LPC" broadly. Formants win
  accuracy AND stability (two independent metrics agree). Single speaker/session -> DIRECTIONAL.
- Future challengers to run through the SAME bench: cochlear/gammatone filterbank, scattering transform,
  source-filter (glottal + tract), tiny learned embedding. Winner = whichever survives cross-session.

## EXP-04 — SENSITIVITY: WHY formants win (2026-07-05, `logs/research-exp04-20260705.log`)
Delta = how far a rep's vector moves under a nuisance, in std-devs of its own spread (LOWER=robust):
| perturbation | MFCC-24 | FORMANT-5 | LPC-8 |
|---|---|---|---|
| noise@20dB | 5.85 | 3.21 | 5.09 |
| noise@10dB | 7.39 | **6.75** | **5.73** (formant loses here) |
| clip@0.5 (saturation) | 1.48 | 0.69 | 1.73 |
| speed x0.8 | 7.18 | 2.50 | 3.52 |
| speed x1.25 | 8.06 | 2.55 | 3.56 |
| lowpass (mic/distance) | 3.91 | 1.60 | 2.23 |
| **AVG** | **5.65** | **2.88** | 3.64 |
- **WHY formants win = RATE-INVARIANCE** (MFCC 7-8 vs formant 2.5 under speed) + distance/mic (3.9->1.6)
  + clipping (1.48->0.69). **Retro-explains the ENTIRE vowel saga: every recurring "slow-style" failure
  (A/E/U/O :slow) was MFCC speed-sensitivity.** Also: formants most robust to the saturation-clipping that
  kills live Y (F016).
- **HONEST weakness (formants' Achilles heel): HEAVY NOISE (10dB) — formant edge evaporates (6.75), raw LPC
  wins there (5.73).** LPC pole-finding degrades under noise. Lands exactly on the user's "noise" concern.
- Claims kept narrow: "ON THIS speaker/session, formant moves less under speed/distance/clipping, NOT under
  heavy noise" (NOT "formants are robust"). n=49/1-speaker, synthetic perturbations.
- **=> challenger #2 EARNED (winner now explained per the advisor rule): a COCHLEAR/GAMMATONE filterbank,
  engineered for the ONE axis formants fail (noise). Add it to bench.py as one fn; judge on same evaluators.**

## EXP-05 — CROSS-SESSION identity preservation (2026-07-05, `logs/research-exp05-20260705.log`) ** FIELD-GRADE **
Two REAL full-letter sessions (Jul-4 105511 train, Jul-5 122553 test — different days, leakage-free, real
renditions NOT synthetic). Cross-session 1-NN letter accuracy (chance 14.3%):
| representation | X-session acc | @5d | per-letter (test) |
|---|---|---|---|
| MFCC-24 | 57.1% | 49.0% | a4 e4 i5 o3 **u1** w7 y4 |
| **FORMANT-5** | **65.3%** | **65.3%** | a2 e5 o5 **u6** w6 **y5** |
| LPC-8 | 28.6% | 42.9% | (collapsed across time — refuted conclusively) |
- **THE GEOMETRY SURVIVED TIME:** formant cross-session 65.3% == its single-session 65.3% -> not a
  one-session artifact; MFCC eroded (59->57), LPC collapsed (41->29). This was the gated field-grade test.
- **Formant wins where the PRODUCT bleeds:** U 1/7->6/7 (the faint-U saga), Y 4->5 (the wall letter) — vs
  today's live production Y 2/7. Honest trade: formant gives ground on A (2 vs 4) and I (3 vs 5); net
  strongly positive, concentrated on the hardest letters.
- Claim (narrow, now cross-session-validated): "on THIS speaker, across two real days, formant preserves
  letter identity — incl. U/Y — better than MFCC at 1/5 the dims." No longer directional. n=1 speaker
  (speaker-invariance still untested -> needs a 2nd speaker someday).
- Escalation ladder all passed: task-metric (exp03) -> dim-control (exp02) -> sensitivity/WHY (exp04) ->
  cross-session survival (exp05). Next challenger per admission rule = cochlear/gammatone (noise axis).

## LIVE PRODUCTION READ (benchmark-20260705-122553, same session): 38/49 = 77.6%
W 7/7, vowels 5-6/7, A 5/7, **Y 2/7** (Y->I x4 + Y->W; the representation ceiling live). Production > bench
numbers because it uses 7+ templates/letter + DTW; the bench compares single-vector REPRESENTATIONS
apples-to-apples, a different question. Faint 4/49; margins healthy (median 3.1).

## EXP-06 — PHYSICS DECOMPOSITION + ABLATION (2026-07-05, `logs/research-exp06-20260705.log`)
Advisor's centerpiece: measure which physical component carries identity, don't assume. Cross-session,
remove one component at a time (negative drop = HURTS):
| component | contribution |
|---|---|
| F (formant position) | **+8.2** (helps most) |
| res (LPC residual/excitation) | +6.1 |
| flux (energy-flow) | +4.1 |
| gd (group-delay proxy) | -2.0 |
| dF (formant velocity) | **-6.1 (hurts)** |
| ddF (formant curvature) | **-10.2 (hurts most)** |
- **REFUTES the advisor's Exp-2/Exp-3 as GENERIC features: whole-clip velocity/curvature of noisy LPC
  formant tracks ADD NOISE, not signal.** Position + excitation + flux carry identity.
- RECONCILIATION: formant-5 (the champion) contains a TARGETED motion feature (F2 onset-slope) and wins
  -> the lesson is "targeted transition = signal; generic whole-clip derivative = noise" + formant-TRACKING
  QUALITY is the bottleneck for any motion feature (derivatives amplify tracking noise).
- HONEST: this full decomposition 38.8% < formant-5 65.3% (its F-block dropped onset/slope; derivatives
  noisy) -> exp06 is a DIAGNOSTIC/map, NOT a new champion. Implied best subset to confirm next = F+res+flux
  (drop the hurting dF/ddF/gd). The framework worked: it measured component value + refuted a plausible idea.

## EVALUATOR #4 (adopted) — CONFUSION LOCALIZATION
Report which confusions DISAPPEAR and which APPEAR per representation (not just avg accuracy). exp05 already
showed formant trades: fixes U (1->6) but loses some A/I. Make this a standard bench output.

## ROADMAP (advisor, adopted — order matters)
1. Validate on MORE same-speaker sessions (3-5 days, not 2).  2. Test SPEAKER INVARIANCE (a few speakers).
3. Expand evaluators: confusion localization + REAL perturbations (recorded background noise, real
   speaking-rate, different mics).  4. ONLY THEN add new representation FAMILIES (noise-robust auditory =
   a CATEGORY: GFCC/PNCC/scattering/modulation-spectrum — not a pre-crowned gammatone).
CLAIM (softened, binding): "the geometry survived across TWO sessions from ONE speaker" — NOT "survived
time" absolutely. Speaker/mic/room/health invariance = untested future layers.

## OPEN RESEARCH QUESTION (logged)
Why does the formant representation rescue U specifically (1/7 -> 6/7)? What is physically different about
U that resonance-position preserves and MFCC destroys? (Richer than "formants are better.")

## EXP-07/08/09/10 — INVARIANT DISCOVERY arc (2026-07-05) — champion STANDS, 3 hypotheses REFUTED
- **EXP-07 Fisher-ratio ranking** (between-letter/within-letter var, pooled across both sessions;
  dimensionless -> no confound): **F2 2.14 · F2onset_slope 1.61 · residual 1.41 · F3 0.79 · F1 0.71 ...
  dF2 0.30 · dE/dt 0.20 · momentum 0.16 · F0/pitch 0.11 (anti-invariant, lowest).** Validates the method
  (pitch SHOULD rank last — same letter, any pitch). NOVEL lesson: the useful motion feature is the
  TARGETED F2-onset-slope (1.61); ALL whole-clip motion aggregates (raw dF2, dE/dt, momentum) rank low ->
  it's TIME-LOCALIZATION not noise-robustness that matters (convergent with F015). Refutes the advisor's
  energy-momentum fix (0.16, near bottom).
- **EXP-08 construct top-5-Fisher**: INVARIANT-5 61.2% > MFCC 57.1% but < FORMANT-5 65.3%; ALL-15 = 51.0%
  (WORST) -> feature SELECTION is real (anti-invariants hurt), but marginal ranking < hand design.
- **EXP-09 greedy forward selection**: 59.2% (picked F2, onset, then ENERGY=anti-invariant) -> LOST to hand
  design even while peeking at test -> greedy overfits/unstable at this data scale.
- **EXP-10 Fisher-GUIDED hand-add**: FORMANT-5+residual = 65.3% (FLAT; residual redundant w/ formants);
  +pitch = 53.1% (−12, sign confirmed); +residual+centroid 63.3%.
- **VERDICT: FORMANT-5 (65.3% cross-session) remains champion; 3 improvement hypotheses (auto-select,
  greedy, +residual) all REFUTED by the bench.** Fisher = reliable NEGATIVE screen (what to avoid), NOT a
  positive generator (marginal relevance != complementary value). **Binding constraint is now DATA: every
  improvement overfit at 2 sessions/14-per-letter.** The framework worked — refuted me 3x in one session.

## DATA DEPENDENCY / next step
The only thing blocking a field-grade verdict: a **2nd full-letter capture session** (a e i o u w y) on a
different day -> then cross-session LOO classification (leakage-free) for formant vs MFCC. Everything else
(code, metric, method) is ready. No production touched; suite + live loop unaffected.

## EXP-02 (superseded by the entries above)
PCA-reduce MFCC to 5d; re-run EXP-01 invariance. PREDICTION: formant-5d still > MFCC-5d. If yes, the
physics win is real on equal footing (A1 dented). If MFCC-5d catches up, the win was dimensionality ->
retract and rethink. Same data, same metric, one variable changed.

## Assumption ledger (from CHARTER)
- A1 (MFCC/FFT best basis): DENTED (formant wins Y/I + 7-letter invariance); EXP-02 tests it on equal dims.
- A2 (waveform/spectrum primary vs physical process): SUPPORTED-directional (3 signals).
- A3 (frame stats vs trajectory): partially in play (F2-onset/slope trajectory features carry Y/I) — own exp later.
- A5/A6 (single-point pressure sufficiency / non-pressure sensing): PARKED — hardware-gated, not falsifiable now.
