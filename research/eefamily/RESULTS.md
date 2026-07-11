# ee-family separability — RESULT (2026-07-11)

**Question:** can Nexa hear B/C/D/E/G/P/T/V/Z on the user's own voice? (offline, on the 63 clips captured
2026-07-11; frozen recognizer reused READ-ONLY, nothing production touched). `ee_separability.py` +
`ee_separability_testcases.md`; log `logs/research-eefamily-separability-20260711.log`. 7/7 test cases pass.

## Headline
The "6.3% benchmark" was **not** a capture or engine failure — it is **100% explained** as out-of-vocabulary
swallowing. On the user's own voice the ee-family is a **real representation wall**: only **Z** is cleanly
separable; B/C/D/E/G/P/T/V collapse into one /iː/ mush.

## Evidence
- **Harness valid:** vowel LOO 1-NN (frozen MFCC+DTW) = **92%** (chance 20%) → the engine works on separable
  classes, so the ee-numbers are trustworthy.
- **Current engine on the ee-family:** whole-clip MFCC-24 LOO = **29%** (chance 11%) — above chance but weak.
- **Confusion (row=truth, col=nearest):** **Z = 7/7 (perfectly distinct)**; everyone else collapses toward
  D/P/T: B 1/7, C 2/7, D 1/7, E 0/7, G 1/7, P 4/7, T 0/7, V 2/7. The shared ee-vowel body dominates the short
  onset consonant (F011/F015 — now confirmed on real captured voice, not just theory).
- **OOV false-accept = 100% (63/63)** against the frozen vowel DB at reject=25 — every ee-clip is *accepted*
  as a vowel (E 45, A 16, I 2), never rejected. This is exactly the "6.3%": a vowel-only classifier
  confidently swallowing /iː/ letter-names. The reject gate is not an OOV detector.
- **Representation comparison (which separates the family best on this voice):**
  whole-clip MFCC **29%** · onset-only 30% MFCC **32%** · consonant-aware static (ZCR/centroid/hi-freq/flux/
  onset-energy) **17%**. Onset focus helps *marginally* (+3); the naive static consonant features are *worse*
  (−12). **No cheap representation swap rescues the family** — this tempers the "just add consonant features"
  idea and matches F015 (naive onset-weighting didn't fix Y/I).

## Is it a representation problem no recordings will fix? — bias vs variance (2026-07-11)
`ee_data_vs_representation.py` (frozen READ-ONLY; 3/3 pass; log `research-eefamily-datavsrep-...log`).
More recordings reduce VARIANCE (noisy boundaries), not BIAS (classes mapped to the same place). Tested
which regime the ee-family is in, vs vowels as the separable control.
- **Class overlap (nearest same-class vs nearest other-class DTW):** VOWELS within **12.5** ≪ between
  **17.0** (ratio 0.73, only 8% of clips stolen by another class) = separable. ee-family within **11.9** ≈
  between **10.6** (**ratio 1.12**, **71% of clips are closer to a DIFFERENT letter than to their own**) =
  the classes sit ON TOP of each other in MFCC-DTW space.
- **Learning curve (accuracy vs templates/letter k=2→6):** VOWELS 0.80→0.85 (already saturated). ee-family
  0.30→0.24, **slope −0.06 = FLAT** — adding templates does not lift it.
- **Verdict: YES — the ee-family is BIAS-limited (a representation/code problem), not data-limited.** The
  overlap is irreducible: more recordings add points to the same overlapping clouds; they cannot draw a
  boundary the representation doesn't encode. At the SAME data budget the vowels are separable (0.85) — so
  for vowels/W/Y/Z data is all that's missing; for B/C/D/E/G/P/T/V a different representation is required.
- **Honest limit:** "no amount" is an inference from overlap + flat-curve at n≤7/1-session/k≤6, not a literal
  infinite-data proof. But the overlap is *structural* (shared ee-nucleus, physics) and the decisive evidence
  is the same-budget contrast (vowels 92% separable vs ee-family 71%-stolen). A 2nd sitting sharpens the
  number; it cannot make overlapping classes separable.

## Is the onset info recoverable on EXISTING data? — the user's "data can't recreate discarded info" (2026-07-11)
`ee_onset_information.py` (frozen READ-ONLY; log `research-eefamily-onsetinfo-...log`). The user challenged
"go record session 2 unlocks it": if whole-clip MFCC discards the onset, session 2 through the same pipeline
just reproduces ~30% and teaches nothing — data cannot recreate discarded information. **Conceded — my "go
record" was wrong and contradicted the bias-vs-variance result.** Then tested the deeper question on the SAME
63 clips (zero new recordings): does an onset-KEEPING representation separate the family?
- whole-clip MFCC-24 **29%** · onset MFCC-13 (keeps C0/burst) **25%** · onset burst/frication static **30%** ·
  formant-transition (F2 onset+slope) **19%** · burst+transition combined 11% (chance; high-dim 1-NN artifact).
- **RESULT: NO onset-keeping representation beats whole-clip MFCC (best 30% vs 29%).** So it is NOT simply
  "MFCC throws away recoverable onset info that a better hand-representation grabs." Two branches I can't
  separate with hand-features: (a) the discriminative onset is **weak AS CAPTURED** (16 kHz, ~5-30 ms stop
  bursts, the trim/gain front-end, this speaker's name productions) = partly a **capture/sensing** limit, not
  only representation; and/or (b) it needs a **LEARNED** representation (CNN/embedding on the raw onset)
  richer than ZCR/centroid/tilt/formant-slope — which would need MORE data to *train* (data matters, but for
  a DIFFERENT representation, not more MFCC).
- **What this settles:** more sessions of the SAME capture+representation pipeline do NOT fix the ee-family —
  now confirmed from BOTH directions (overlap+flat-curve AND no onset representation separates them). The
  unlock is a representation/capture experiment on existing data, NOT recording. Session 2 is worth it ONLY
  for (i) adopting the SEPARABLE letters (Z) and (ii) cross-session-VALIDATING a representation that first
  wins on session-1 data. Honest limit: hand-features are not the ceiling; a learned model / higher-SR
  capture is the untested next step, and whether the info is even *present* to recover is still open.

## WHERE in the pipeline is it lost? — stage decomposition + information ceiling (2026-07-11)
Every production consumer sits on ONE engine (capture→MFCC→DTW→min), so more data can't localize the loss.
`ee_information_ceiling.py` opens the box on the existing 63 clips (frozen READ-ONLY; 3/3 pass; log
`research-eefamily-ceiling-...log`). Decomposition, all on the SAME clips:
- **[engine]** MFCC-24 + DTW + 1-NN (production) = **29%**
- **[matching]** MFCC-24 + MEAN-POOL + 1-NN (no alignment) = **29%** → DTW/alignment is **NOT** the bottleneck.
- **[CEILING]** rich, time-preserving log-mel split into onset/mid/coda thirds + nearest-centroid = **25%**;
  + 1-NN = **27%** → a richer representation that KEEPS the onset does **not** beat the engine.
- **[permutation control]** ceiling on shuffled labels = **12%** ≈ chance 11% → the ceiling is real, **not
  overfitting**.
- **[vowel control]** engine 94% / ceiling 97% → the harness lights up on separable classes, so a null ee
  result is not a broken method.
- **LOCALIZATION:** the bottleneck is **not decision (min)** and **not matching (DTW)** — it is **upstream**,
  and even the best representation buildable from these clips can't exceed ~28%. **=> the discriminative ee
  information is WEAK AS CAPTURED (a capture/sensing limit), not merely an MFCC choice.** The 16 kHz capture +
  trim/gain front-end leaves too little of the short stop-burst/VOT/place cue to recover. A better *engine* on
  these clips won't fix it; the levers are **CAPTURE** (higher sample rate / closer mic / consonant-preserving
  front-end) and/or a **LEARNED model with much more data** — NOT more sessions of the same pipeline.
- **Honest limit:** the nearest-centroid ceiling is a **lower bound** — a learned CNN could exceed it, so this
  does not *prove* the info is absent; it proves no representation *we can hand-build from these clips*
  recovers it, and the permutation+vowel controls make that trustworthy. Localized entirely on existing data.

## Verdict / decision
- Capture: **succeeded** (63/63 usable clips, verified). The corpus is good.
- The ee-family cannot be recognised by the frozen vowel-tuned whole-clip MFCC engine (by design — F011).
  **Z is the one exception** (voiced-fricative onset makes it distinct) and is the most adoptable.
- **NEXT (gated, isolated — never a frozen edit):** stage-train these in a COPIED DB → per-letter 7-style
  self-benchmark → joint gate vs the frozen vowels (no protected-clip regression) → adopt only what passes.
  Expectation: **Z passes**; the B/C/D/E/G/P/T/V mush likely does NOT yet on whole-clip MFCC — it needs more
  data (a 2nd sitting for cross-session) + the continual-learning loop + eventually a learned onset/consonant
  representation, not a static-feature swap.
- **BOUNDS (Rule 17):** ONE voice by design (not a limitation); n≈7/letter, single session; within-session
  LOO (cross-session robustness needs a 2nd sitting); consonant features are summary statistics only; frozen
  engine untouched throughout.
