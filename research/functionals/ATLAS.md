# GENERATOR COORDINATE ATLAS (EXP-22, 2026-07-06)
The map the research is building: which PHYSICAL OPERATOR governs which speech distinction, under finite-prototype
NN recognition. Cell = |AUC-0.5| = sensitivity of a family's class-separation to that operator (how much it moves
F's left tail). Discipline: this is rung-1 OBSERVATION ("on this dataset"), NOT a law. Pure DSP from raw; isolated.

## Sensitivity matrix (dF/dtheta)
```
family (type)   voi_on voi_rise cen_on cen_rise hf_on zcr_on eng_rise dur  f0  flux lowhi cen_nuc
J/K (consonant)  .15   .28*    .11   .26*    .09  .17   .19    .03  .11  .13  .23  .17
Y/I (glide)      .12   .04     .28*  .22     .21  .31*  .05    .05  .03  .03  .15  .03
W/U (glide)      .21   .16     .40*  .26     .41* .08   .36    .22  .18  .41  .05  .11
A/E (vowel)      .01   .04     .21   .20     .30* .17   .01    .03  .08  .28* .11  .09
U/O (vowel)      .14   .14     .49*  .41     .45* .26   .18    .04  .23  .09  .28  .18
A/U (vowel)      .10   .12     .17   .21     .03  .07   .26    .02  .07  .03  .21  .36*
```
(operators: voi=periodicity/source, cen=spectral centroid/filter, hf=HF-energy/turbulence, zcr=noisiness,
eng_rise=amp dyn, dur=timing, f0=source freq, flux=spectral change/transition, lowhigh=resonance balance,
_on=onset _nuc=nucleus _rise=nucleus-onset)

## STRUCTURE — three physical subspaces by phonetic class (the science)
- CONSONANT (J/K): voi_rise .28, cen_rise .26 -> SOURCE / VOICING. Voicing is consonant-specific (0.01-0.16 for
  all vowels).
- GLIDE (Y/I, W/U): cen_on .34, hf_on .31, flux -> TRANSITION / onset-spectral (moving sounds).
- VOWEL (A/E,U/O,A/U): cen_on/cen_nuc/cen_rise .27-.29 -> FILTER / FORMANT (resonance frequency).
- NUISANCE CONFIRMED: duration (0.02-0.22, mostly <0.05) and f0 (0.03-0.23) separate almost nothing -> rate/pitch
  are gauge/nuisance coordinates (independent confirmation of EXP-09/11), not identity.

## Honest limits
- Operators NOT orthogonal (cen_on/cen_nuc/cen_rise/hf all spectral-correlated) -> atlas OVERSTATES dimensionality.
  Next: orthogonalize (PCA/cluster the operators) for the true independent-coordinate count.
- Pooled AUC != cross-session usability (EXP-19) -> the atlas says WHERE to look, not that a coordinate ships.
- n=14-44, 1 speaker, few sessions; S/F absent (features only, no raw). Every cell = "on this data".

## Open questions this atlas opens (rungs 2-5)
- Orthogonalize operators -> how many INDEPENDENT coordinates? (dimensionality of speech identity)
- Do families cluster into subspaces? (YES here: consonant/glide/vowel -> 3 operator groups; replicate on more)
- Is there an INVARIANT I(theta) constant across rate/loudness/mic/session but changing across letters?
- Can ONE operator explain multiple families? (voicing=consonants; centroid=vowels -> partial yes)
- Cross-session usability of each dominant coordinate (the EXP-19 test per family).

## EXP-23 — ORTHOGONALIZED: effective dimensionality + variance != discrimination
PCA of the 12 standardized operators over 128 utterances:
- EFFECTIVE DIMENSIONALITY = participation ratio 6.4 (7 PCs for 90% var) -> the 12 operators are ~half-redundant;
  speech identity here is ~6-7 independent physical coordinates (multi-dim confirmed + quantified).
- Independent axes (loadings): PC1 onset-spectral (cen/zcr/hf, 27%); PC2 steady formant (cen_nuc, 17%);
  PC3 transition-vs-voicing (flux/voi, 15%); PC4 amplitude dynamics (11%); PC5 pitch (9%).
- KEY: discrimination lives in MID-variance PCs (J/K->PC2, A/E->PC6, A/U->PC4), NOT the top-variance PC1 (shared
  onset-spectral). The loudest physical variation is NOT identity-bearing -> variance != discrimination.
- Unsupervised PCA MUDDIES the discriminative atlas (buried J/K-voicing in PC3 w/ flux) -> the RAW-operator atlas
  (EXP-22) is the better DISCRIMINATIVE map; PCA answers "how many" (~6-7) not "which discriminates".
- Caveat: PR is PANEL-DEPENDENT ("~6-7 among these 12 operators", not universal); n=128, 1 speaker, unsupervised.
- Next rung: SUPERVISED (LDA-style) orthogonalization per family for a clean discriminative-axis count (overfit
  risk at this n); or the INVARIANT search I(theta).

## EXP-24 — INVARIANT search (conservation-law target): NO strong global invariant; identity is MULTI-LOCAL
Per-operator identity/nuisance ratio F = between-letter var / within-letter across-style var (9 letters, n=128):
- Weak global invariant only: cen_on 1.15, hf_on 1.00 (onset spectral character) — F~1.1 = identity barely exceeds
  nuisance variance; NO conservation law (F>>1). F-weighted combination I(theta)=1.07 (~best single -> no gain).
- KEY: voicing is NUISANCE-dominated GLOBALLY (voi_on 0.37) despite being J/K's strongest LOCAL coordinate —
  because MOST letters are voiced, voicing barely varies across the vocabulary; it discriminates only WITHIN the
  consonant subspace. => identity coordinates are LOCAL, not global; NO single global identity invariant.
- Nuisances confirmed a 3rd way: dur 0.14, f0 0.30, eng 0.20, lowhigh 0.17 (rate/pitch/loudness = gauges; now shown
  by EXP-09 affine + EXP-21 GPD + EXP-24 F-ratio, three independent methods).
- Caveat: "nuisance"=within-session styles only; 9 letters, n=128, 1 speaker; F-ratios noisy.
CONCLUSION: speech identity has no strong single conservation law; it is irreducibly MULTI-LOCAL (different
coordinates per family). This is the honest capstone of the coordinate analysis — consistent with the whole atlas.

## EXP-27 — S/F frication coordinate FOUND (coda spectral centroid) + region-awareness fix
S/F raw captured. Coda (frication phase = last third of "es"/"ef") spectral centroid: **S=3367 Hz vs F=952 Hz,
AUC 0.90** (hf>4kHz AUC 0.92). Confirmed physics: /s/ sibilant high, /f/ flat/broadband low. THIRD validated
physical coordinate (after voicing=J/K, formant=vowels): **coda-frication centroid = S/F**.
- Coda-localized: cen_coda 0.90 >> cen_whole 0.78 (whole-clip dilutes it with the shared /E/ vowel).
- METHOD FIX: the observe() panel (onset/nucleus regions) MISSED S/F (row max 0.30) -> the atlas must be
  REGION-AWARE: onset (onset-consonants J/K), coda (coda-fricatives S/F), nucleus (vowels), onset/transition (glides).
- Honest scope: S/F 2-way already 92.9% in MFCC (EXP-04); S/F's real problem is MULTI-CLASS placement. Coda-centroid
  is a clean COMPLEMENTARY axis (gain-invariant, MFCC-underweighted); its value for fixing placement needs a fusion
  test (untested, like EXP-17 for J/K voicing). n=14, 1 session.

## UPDATED ATLAS (region-aware coordinates per phonetic class)
  CONSONANT-onset (J/K)  -> VOICING (voi_rise; onset region)
  FRICATIVE-coda  (S/F)  -> CODA SPECTRAL CENTROID (AUC 0.90; coda region)   [EXP-27]
  GLIDE (Y/I, W/U)       -> onset spectral / transition (cen_on, zcr, flux)
  VOWEL (A/E,U/O,A/U)    -> FORMANT (nucleus centroid)
  NUISANCE (all)         -> rate/pitch/loudness/duration (weak, gauge)

## Milestone framing (user, 2026-07-06)
Goal = "the first empirical atlas of physical observables governing speech-class separation under finite-memory
recognition" — NOT "a better recognizer." This file is the v0 atlas (6 families x 12 operators, 1 speaker).
