# NEXA V2 Physics Research — Full Report (Phase I)
**Dates:** 2026-07-04 → 2026-07-05  ·  **Status:** Phase I COMPLETE & FROZEN  ·  **Scope:** 1 speaker, 2 sessions, 7 letters (a e i o u w y)
**Companion files:** `CHECKPOINT.md` (terse ledger), `FROZEN_BENCHMARK.md` (immutable eval), `CHARTER.md` (isolation + assumption audit), experiment scripts `exp01–exp21` + logs `logs/research-exp*-20260705.log`.

> This is the self-contained narrative record: the MOTIVE, every experiment (what / why / result), what we
> learned, what we refuted (including our own claims), the honest limits, and the course-correction. Written
> so the work can be reconstructed and judged from scratch. All isolated from production (Rule 11/13), E: only.

---

## 1. MOTIVE — why this research existed
**Product vision (unchanged):** NEXA is a continual-learning *digital child* that learns spoken letters from
one teacher via the correction loop (hear → respond → get corrected → learn → improve). The moat is the
**adaptation loop**, not a static recognizer.

**Why V2 research was opened:** V1 (MFCC + whole-clip DTW + the gated learning loop) grew to 6–7 letters
(A E I O U W, then Y), then hit a **representation ceiling on "wall" letters** — spoken letter-NAMES that
share a vowel nucleus (F010/F011/F015): Y("why") steals I("eye"); the /iː/ "ee-family" (B C D E G P T V Z)
collapses; consonants need onset/burst cues whole-clip MFCC underweights. The roadmap goal: **grow to all
26 letters by finding a representation that makes wall letters SEPARABLE, then ADOPT them via the joint
gate.** V2's one-line goal: *represent the consonant/onset/burst information MFCC+whole-clip-DTW loses.*

**The scientific hypothesis under test:** *a physics-of-production representation (vocal-tract resonances /
formants) preserves letter identity better than the generic MFCC spectrum — and does so more robustly to
loudness, rate, and speaker size.*

---

## 2. SETUP — data, benchmark, method, discipline
- **Data:** raw audio captured via the canonical benchmark format (`run_benchmark.ps1 --save-raw`), 7 letters
  × 7 styles/session, `eval/v2_raw/`. Two sessions (Jul-4 `105511`, Jul-5 `122553`) → leakage-free
  cross-session split (train one day, test the other). n=49 test clips, chance = 14.3%.
- **Frozen benchmark (FROZEN_BENCHMARK.md):** split + preprocessing + 5 metrics pinned as an INSTRUMENT
  after exp18. Methods are measured *against* it; changing it = Benchmark v2, never edit v1.
- **Metrics that matured over the project:** cross-session 1-NN accuracy → + dimensionality control →
  + sensitivity (Δ under nuisance) → + identity preservation → + Fisher invariance ranking → + margin
  distribution → + paired bootstrap CI → + McNemar exact → + complementarity (Q, oracle) → + train-calibration.
- **Discipline (why it matters):** every claim held to a confound check and a significance test; the bench
  refuted ~14 ideas including **3 of our own over-claims**. Isolation: reads `eval/v2_raw` + frozen
  primitives READ-ONLY; writes nothing production; production imports nothing from `research/`.

---

## 3. EVERY EXPERIMENT — what, why, result
(All cross-session unless noted; “champion baseline” shifts as understanding improved.)

| # | what we did | why | result |
|---|---|---|---|
| probe | Y/I: formant vs MFCC separability | first test of the physics hypothesis on the hardest known pair | FORMANT silhouette +0.150 & x-session 71–79% vs MFCC +0.042 & ~chance → **physics carries Y/I; MFCC largely loses it** |
| exp01 | invariance ratio (between/within) 7 letters | does formant hold identity across renditions? | FORMANT 1.62 > MFCC 1.25 (later found CONFOUNDED) |
| exp02 | dimensionality control on the ratio | is exp01 just fewer dims? | **ratio is dimensionality-confounded** (MFCC-2d 1.67 "wins") → exp01 headline RETRACTED |
| exp03 | task metric: 7-letter LOO, matched 5d | a metric compression can't game | **FORMANT-5 65.3% > MFCC-24 59.2% > MFCC-5 44.9%** → formant wins on a clean metric |
| exp04 | sensitivity: Δ under noise/clip/speed/lowpass | *why* does formant win? | **rate-invariance** (MFCC 7–8σ vs formant 2.5σ under speed) + distance + clipping; **weakness = heavy noise**. Retro-explains the whole V1 "slow-style" failure saga |
| exp05 | cross-session (real 2nd day) | does the geometry survive TIME? | **FORMANT 65.3% == its single-session score**; MFCC eroded to 57.1%, LPC collapsed 28.6%. Formant rescues U (1/7→6/7) & Y — field-grade |
| exp06 | physics decomposition + ablation | which physical component carries identity? | position (F +8.2), excitation (res +6.1), flux (+4.1) help; **generic velocity/curvature HURT** (ddF −10.2) — but that's *noisy finite differences*, not "motion is useless" |
| exp07 | Fisher invariant ranking (dimensionless) | rank physical quantities by identity-invariance | **F2 2.14 · F2-onset-slope 1.61 · residual 1.41 · … · F0/pitch 0.11 (LAST)**. Pitch ranking last VALIDATES the metric. Novel: useful motion is TIME-LOCALIZED (onset), not whole-clip |
| exp08 | build a rep from top-Fisher features | can we auto-generate a rep? | INVARIANT-5 61.2% (> MFCC, < hand-design 65.3%); **ALL-15 = 51% (worst)** → feature selection is real; marginal ranking < hand design |
| exp09 | greedy forward selection | combination-aware auto-selection | 59.2%, picked a known anti-invariant (energy); **overfits, lost to hand design** |
| exp10 | Fisher-GUIDED hand-add (+residual, +pitch ctrl) | use the diagnostic to guide, not auto-select | +residual FLAT (redundant); **+pitch −12pts (sign confirmed)** → Fisher = reliable NEGATIVE screen, not a generator |
| exp11 | vocal-tract GEOMETRY (Kelly-Lochbaum tube) | is physical topology a better invariant? | REFLECTION 46.9% / LAR 42.9% / **AREA 26.5%** — all lose (same LPC info, worse-conditioned; AREA amplifies noise). Cross-SPEAKER claim untestable at 1 speaker (queued) |
| exp12 | trajectory geometry + energy-weighting | speech is a curve, not a point | **energy-weighted means 69.4% (> 65.3%)** = first thing to beat plain formant; trajectory geometry weak alone but helps I (letter-specific) |
| exp13 | scale-invariance via synthetic VTL warp | cross-speaker MECHANISM (no 2nd speaker yet) | LOGDIFF more warp-robust than ABS — reported "~4×" (later CORRECTED) |
| exp14 | CLR + PCA-scale-sep + β-curve + Mahalanobis | principled scale removal; is classifier the wall? | **PCA-scale REFUTED** (cos 0.384; no scale variation at 1 speaker); CLR≈LOGDIFF; **Mahalanobis = Euclidean**; **exp13 "4×" RETRACTED** (β-selection artifact) |
| exp15 | estimator quality (uniform/energy/bw/inv-var) | improve estimation, not the feature | **ENERGY best (69.4%)**; bandwidth/inverse-variance/E-B all lose; diag-Mahalanobis < Euclidean → estimator & classifier NOT the bottleneck |
| exp16 | DTW on formant TRAJECTORIES (sequence model) | keep temporal structure vs collapse to a vector | trajectory 69.4% > static 65.3%; **exposed MFCC-DTW = 75.5%** (real baseline, not the mean-pool strawman we'd been using) |
| exp17 | derivative-DTW + bandwidth-weighted DTW | motion & confidence INSIDE the alignment | bandwidth-weighted 73.5% (cubic-smoothing confound); derivative helps |
| exp18 | CONTROLLED (raw frames): PLAIN/BW/DERIV/MFCC + margins | resolve exp16↔17 mismatch; clean numbers | **PLAIN=69.4% reproduces exp16** (confound resolved); **BW-formant 81.6% > MFCC-DTW 77.6%** — but margins flat (borderline flips) |
| exp19 | paired BOOTSTRAP + per-clip/letter attribution | is 81.6% real or a fluke? | **BW−PLAIN real (P=0.97)**; **BW−MFCC NOT established (P=0.67, CI straddles 0)** → "beats production" RETRACTED; gains spread across letters |
| exp20 | complementarity + McNemar + fusion plausibility | is it a tie? is fusion possible? | **McNemar p=0.77 (TIE)**; Q=0.58, double-fault 8%, **oracle 91.8%**; confidence-pick 85.7% (plausible) |
| exp21 | train-calibrated fusion + bootstrap | honest fusion (no test peeking) | fusion 85.7% (clean) but **+4 NOT significant** (CI [−4,+12]) → promising, sub-significant |

---

## 4. WHAT WE GOT — established findings (all confidence ≤ Medium-High; n=49, 1 speaker)
1. **Physics representation carries letter identity, and *why*:** formants win by **rate/distance/clipping
   invariance** (exp04), survive a real 2nd day (exp05), and rescue the exact letters production bleeds on
   (U, Y). This retro-explains V1's entire "slow-style" failure saga as MFCC speed-sensitivity.
2. **The invariants are measurable and sensible:** F2 (tongue position) + F2-onset-slope + residual
   (excitation) carry identity; **pitch is the anti-invariant** (ranks last — validates the whole method).
3. **Uncertainty modeling > new features:** the single biggest durable lever was **confidence weighting
   (1/bandwidth) INSIDE the DTW local cost** (exp15 vs exp18: 1/B in the *average* barely helped; inside DTW
   it's the win). This is the project's central lesson — a *statistical-signal-processing* result, not a
   descriptor.
4. **Two contenders, statistically tied:** MFCC-DTW (shipped V1, 77.6%, robust margins) and
   bandwidth-weighted formant-DTW (81.6%, 3 dims, fragile margins) are indistinguishable (McNemar p=0.77).
5. **They are error-complementary** (oracle 91.8%); train-calibrated confidence fusion reaches 85.7%
   (promising, sub-significant) — a real *hybrid* opening.
6. **The durable asset is the METHOD + the frozen benchmark instrument**, not any single representation.

## 5. WHAT WE REFUTED (equally valuable — do not retry without new data)
- Raw LPC coefficients (exp11: worse than MFCC). Vocal-tract AREA/LAR geometry, same-speaker (exp11).
- The invariance-RATIO metric (exp02: dimensionality-confounded). PCA-scale-separation (exp14: needs
  multi-speaker data). CLR-superiority (exp14: ties LOGDIFF). Mahalanobis full & diagonal (exp14/15:
  = Euclidean → classifier not the bottleneck). Bandwidth/inverse-variance *averaging* (exp15).
  Generic whole-clip velocity/curvature (exp06). Auto-feature-selection beating hand design (exp08/09).
- **Our own over-claims, caught by the framework:** the mean-pool MFCC "strawman" baseline (exp16), the
  "log-diff ~4× scale-robust" (exp14 retracted the β-selection artifact), "formant beats production"
  (exp19 bootstrap retracted it to a tie).

## 6. HONEST LIMITS
- **n=49, ONE speaker, TWO sessions.** Every CI is **Level-1** (clip bootstrap within one session pair);
  across-day/mic generalization (**Level-2**) is UNMEASURED. Cross-**speaker** is entirely UNTESTED.
- The oracle 91.8% is a **theoretical ceiling under a perfect selector**, not achievable.
- Synthetic VTL warp is a proxy, not a real speaker (asymmetric; it misled us once).

## 7. WHAT V2 ACHIEVED, AND THE COURSE-CORRECTION (2026-07-05; fairer framing per advisor)
**V2 achieved a legitimate milestone, NOT a waste.** It answered a real prerequisite: *"is an improved
representation within the current acoustic family promising enough to replace MFCC-DTW?"* — answer: a
rigorous **NO**. (Had exp18 shown formant 95% / MFCC 62%, we'd have switched instantly; falsifying that was
worth doing. A negative result is a result.)
**The real mistake was NO STOP-CRITERION from the start** — the "freeze and return to roadmap" rule emerged
organically around exp18-21 instead of being pre-registered at exp01. THAT is why it felt like drift.
**Scope precision:** the goal was *wall* letters (the 20 we don't have), but the benchmark = {a,e,i,o,u,w,y}
= 6 solved vowels + W + Y. So V2 conclusively showed *no rep in the LPC/formant/DTW family beats MFCC on the
tested set, and Y (a wall letter) stayed hard even with the best rep* → STRONG INFERENCE the family won't
crack wall letters — but the ee-family/consonants were **never directly captured**. The direct test of
"can we do wall letters" IS Box B (below): attempt adoption via the loop+gates; success/failure is the
measurement. Zero new letters were adopted during V2 — that is the gap to close now.
- V2's genuine deliverable is the **negative result: "no representation significantly beats MFCC-DTW → do
  NOT swap the engine."** That saves a rewrite — a valid, valuable conclusion.
- **Rejected:** productionizing the V2 recognizer (nothing significant to ship; replaces working V1 with
  tied complexity) and further static experiments (exp22 = deeper drift).
- **Corrected center of gravity:** back to the PRODUCT. The **continual-learning loop + joint gates** is the
  ONLY proven alphabet-growth mechanism (W & Y adopted that way; U 53→100% cross-session). Grow the alphabet
  with the engine we HAVE; resume the A-Z roadmap phases (capture next wall family → joint gate → adopt what
  passes). If a representation is tested again, test it **on wall letters**, never on solved vowels.

## 8. GOVERNANCE — adopted from this postmortem (the rules that prevent the next 6-month orbit)
**THREE-BOX MODEL (research lead's framing):**
- **BOX A — Frozen knowledge:** COMPLETE. Benchmark instrument + method + Phase-I findings. Regression suite.
- **BOX B — Alphabet growth:** RESUME NOW. The product. Grow toward A-Z with the engine we HAVE (MFCC-DTW +
  continual-learning loop + joint gates). This ALSO directly answers V2's unfinished wall-letter question.
- **BOX C — Fundamental sensing:** PARKED (not abandoned). Reopen ONLY with a genuinely NEW physical
  hypothesis — a *different sensing family*, not another DTW-weight/LPC/formant variation (exp01-21 were all
  one family). Examples of "new family" (illustrative): wave-propagation, articulatory inversion, resonance
  fields, scattering, physical state estimation. Changing DTW weights is NOT a new architecture.

**STANDING GOVERNANCE RULES (would have prevented the drift):**
1. **Milestone-gating:** every research task must state WHICH PRODUCT MILESTONE it unlocks. If it can't, it
   goes to the research BACKLOG, not the active roadmap.
2. **Pre-registered stop-criterion:** every research track declares up front, "freeze if after N experiments
   nothing convincingly beats the incumbent / no new capability appears." No open-ended research.
3. **Long-term ambition preserved:** the fundamental-sensing goal ("perceive speech a new way, not a bigger
   MFCC/2B-param model") stays alive in Box C — pursued when a new hypothesis exists, not by grinding the
   current family.

## 9. WHAT CARRIES FORWARD
- **Keep:** the frozen benchmark instrument, the method (measure→validate→retract), the bandwidth-in-DTW
  confidence idea (parked as a candidate loop improvement), the complementarity/fusion opening (needs
  multi-session data), the Speaker-2 controlled-capture protocol + toolkit (LOGDIFF, VTLN warp, Procrustes).
- **Do next (product, not research):** resume alphabet growth via the loop + gates. V2 physics = FROZEN
  background track, re-opened only when a concrete production/adoption decision depends on it.
