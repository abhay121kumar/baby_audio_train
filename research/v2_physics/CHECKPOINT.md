# V2 PHYSICS RESEARCH — CHECKPOINT & PROGRESS LEDGER
> **The living scoreboard of the representation-discovery track.** Every experiment, success AND failure,
> with proof (log file per row). Updated CONTINUOUSLY — every new experiment/session appends here.
> Created 2026-07-05 (user-required checkpoint). Everything isolated; production frozen; all on E:.

---

## ⭐ CHECKPOINT #1 — 2026-07-05 (the foundation checkpoint)

### The one-line state (UPDATED CP#6)
**On cross-session (1 speaker, 2 sessions) MFCC-DTW (shipped V1, 77.6%) and bandwidth-weighted formant-DTW
(81.6%, 3 dims) are a STATISTICAL TIE (BW-MFCC 95%CI [-10,+18], P=0.67) — "formant beats production" is
RETRACTED. Established: bandwidth-weighting genuinely improves formant-DTW (69.4→81.6, P=0.97) via
confidence INSIDE the DTW cost (exp18/19). The two are ERROR-COMPLEMENTARY (trade 6 vs 5 different clips)
-> a HYBRID/ensemble is the most promising direction, more than either alone. Bench = 19 experiments,
~14 refutations incl. 3 of my own over-claims; binding constraint = DATA (more sessions to break the tie;
speaker #2 for universality). Next high-EV: hybrid ensemble, pole-tracking (Hungarian), then speaker #2.**

### The champion (what would ship if V2 shipped today)
`FORMANT-5 = [F1, F2, F3, F2-onset, F2-slope]` — vocal-tract resonances + the targeted onset transition.
5 numbers. Beats the production MFCC-24 representation on every controlled comparison.

---

## 📈 NORTH-STAR PROGRESS METRIC (the "are we improving?" number)
**Cross-session letter identification** — train on one real day, test on another (leakage-free, chance 14.3%).
This is THE metric because it can't be gamed by dimensionality, compression, or same-session leakage.

| date | best representation | cross-session acc | data scale | note |
|---|---|---|---|---|
| 2026-07-05 | FORMANT-5 | 65.3% | 2 sessions, 1 speaker, 7 letters | vs MFCC-*mean-pool* 57.1% (a STRAWMAN baseline — see correction) |
| 2026-07-05 | FORMANT-5-EW (energy-weighted) | 69.4% | 2 sessions, 1 speaker | best STATIC formant rep |
| **2026-07-05** | **MFCC-DTW (= PRODUCTION V1)** | **75.5-77.6% (TRUE CHAMPION)** | 2 sessions, 1 speaker | exp16/17: sequence model, 24 dims; matches live prod 77.6% |
| 2026-07-05 | BANDWIDTH-WEIGHTED formant-DTW (RAW) | 81.6% (point) — **TIE with MFCC** | 2 sessions, 1 speaker | exp18/19: highest point-acc BUT BW-MFCC 95%CI [-10,+18] straddles 0 (P=0.67) = statistically TIED with MFCC-DTW; BW-PLAIN gain real (P=0.97). Complementary to MFCC → hybrid candidate. NOT crowned |
| (next entry) | | | | append after every new session/experiment |

> **⚠️ MAJOR CORRECTION (exp16, 2026-07-05):** the whole V2 formant search compared against MFCC *mean-pool*
> (57.1%, static/crippled). The REAL MFCC baseline is MFCC-**DTW** (the shipped product) = **75.5%**, which
> BEATS the formant champion (69.4%). Formants are the best STATIC summary but lose to full-spectral MFCC
> once the temporal sequence is kept (DTW). **The V2 bar is now 75.5%, not 57.1%. No V2 rep has beaten
> production yet.** What formants still offer: higher margin (1.43 vs 1.09), scale/rate robustness (exp04),
> 5 dims, interpretability. Realistic V2 niches: HYBRID (MFCC-DTW accuracy + formant margin/robustness gate)
> or the noise/cross-speaker regime. This is the bench preventing a downgrade-disguised-as-progress.

**How to read progress:** this number should climb as (a) representations improve AND (b) survive MORE
sessions/speakers. If it climbs only when data shrinks or conditions narrow -> NOT progress, write it down.
Secondary metrics: stability (rendition spread; formant 1.95 vs MFCC 5.54) · per-letter identity
preservation (watch U and Y specifically) · confusion localization (which pairs vanish/appear).

---

## 🏁 PHASE I COMPLETE — "Single-Speaker Representation & Estimation" (declared 2026-07-05, CP#9)
Work package CLOSED and FROZEN. The scientific narrative (why each phase followed the last):
1. **Feature search** (exp01-12) — candidate representations; formants beat MFCC *statically*, LPC refuted.
2. **Estimator refinement** (exp15) — energy-weighting beats fancier estimators (theory-optimal loses at small n).
3. **Sequence modeling** (exp16) — trajectory > static; exposed MFCC-DTW as the real (non-strawman) baseline.
4. **Uncertainty modeling** (exp17/18) — confidence (1/bandwidth) INSIDE the DTW cost = the biggest durable win.
5. **Statistical validation** (exp19/20/21) — bootstrap, McNemar, complementarity, calibrated fusion; killed
   3 of my own over-claims (strawman baseline, "4×", "formant beats production").
6. **External validity** — DEFERRED to Phase II (needs new speakers/sessions).
DELIVERABLES: frozen benchmark v1 (instrument) + 21 experiments + knowledge map + this narrative.
The durable asset is the METHOD (measure→validate→retract), not any single representation.

## 🚀 PHASE II — "Generalization & Estimation Robustness" (opens next; distinct objective)
Clean boundary: Phase I = what works on ONE controlled speaker; Phase II = does it SURVIVE new speakers,
sessions, and realistic variability. Ordered work (none needs a new descriptor):
- **A. Level-2 uncertainty:** more same-speaker sessions -> SESSION bootstrap (across-day CIs), not just clip.
- **B. Pole-tracking (Hungarian):** highest-EV estimation fix. STRONGER rationale now: confidence weighting
  only helps if pole#2-today == pole#2-tomorrow; frame-to-frame pole assignment makes the confidence model
  internally CONSISTENT (not just "better formants").
- **C. Calibrated fusion on more data:** the exp21 fusion (85.7%, sub-significant) re-tested for Level-2.
- **D. Speaker #2** (controlled-capture protocol on file) -> Benchmark v2 (cross-speaker); v1 untouched.

## 🧱 FOUR-LAYER MODEL (advisor — 3 of 4 open layers are about UNCERTAINTY, not features)
| layer | status | next work |
|---|---|---|
| Representation | mostly mature | no new descriptors without a strong physical hypothesis |
| Estimation | ACTIVE | pole-tracking (Hungarian), confidence estimation |
| Decision rule | ACTIVE | calibrated fusion (data-efficient: logistic/isotonic, NOT neural) |
| Validation | ACTIVE | frozen benchmark, bootstrap, McNemar, Speaker #2 |

## 🗺️ KNOWLEDGE MAP (advisor #6 — questions + CONFIDENCE, the durable view; guards "promising"≠"established")
| question | status | confidence | evidence |
|---|---|---|---|
| static vs trajectory signal model | trajectory > static (+4) | Medium | exp16 |
| frame estimator (uniform/energy/bw) | energy-weighting best | Medium | exp15 |
| bandwidth weighting improves formant-DTW | STRONG (P=0.97, CI grazes 0) | Medium-High | exp18/19 |
| BW-formant > MFCC-DTW | NOT established — TIE (McNemar p=0.77) | (tie) | exp19/20 |
| BW & MFCC complementary | YES, moderate (Q=0.58, oracle 91.8%) | Medium | exp20 |
| confidence fusion beats singles | PROMISING (85.7%, clean train-calib) — +4 NOT significant | Low-Medium | exp20/21 |
| classifier is the bottleneck | NO (Euclidean = full/diag Mahalanobis) | Medium-High | exp14/15 |
| scale-normalization (LOGDIFF) mechanism | supported in PROXY only; asymmetric | Low | exp13/14 |
| pole-tracking (Hungarian) reduces error | UNTESTED (queued, high-EV) | None | — |
| cross-speaker generalization | UNANSWERED — the big open question | None | needs Speaker #2 |
| replication of any single-session gain | UNANSWERED (all n=49, 1 speaker) | None | needs more sessions |

> **⚠️ ALL confidences ≤ Medium-High** — everything rests on n=49, 1 speaker, 2 sessions. Nothing is
> "High" until it replicates on more sessions / a 2nd speaker. Fusion captures ~40% of oracle headroom
> (85.7 of the 81.6→91.8 range) — real but sub-significant.
> **⚠️ Two more scoping caveats (advisor):** (1) every CI here is LEVEL-1 (clip bootstrap within ONE session
> pair) — it does NOT measure across-day/mic generalization (that's Level-2, unmeasured). (2) the 91.8%
> oracle = THEORETICAL ceiling under a perfect selector, NOT achievable.

## 🔬 DISCIPLINE SHIFT (advisor #7, noted explicitly)
The track has moved from **feature engineering** ("which descriptor?") to **statistical signal processing**
(uncertainty, confidence weighting inside the matcher, bootstrap/McNemar validation, measurement quality,
error-complementarity). The bandwidth win is the emblem: not a new feature — a change in *how much we trust
each observation* — that beat several new descriptors. Future gains are expected from modeling uncertainty
and estimation quality (pole-tracking, fusion, calibration), not new descriptors.

## ✅ SUCCESSES (with proof)

| # | finding | evidence (log) |
|---|---|---|
| S1 | Formant separates Y/I where MFCC is at chance: cross-session Y/I 1-NN **75% vs ~50%** | `logs/formant-probe-20260705.log` |
| S2 | Formant-5 beats MFCC at MATCHED dims (65.3 vs 44.9) AND full MFCC-24 (59.2) — task metric, confound-immune | `logs/research-exp03-20260705.log` |
| S3 | WHY formants win = **rate-invariance** (MFCC moves 7-8σ under speed, formant 2.5σ) + mic/distance + clipping robustness. **Retro-explains the entire V1 "slow-style" failure saga** | `logs/research-exp04-20260705.log` |
| S4 | **THE FIELD-GRADE RESULT: geometry survived across two real days** — formant 65.3% cross-session == its single-session score; rescues U (1/7→6/7) and Y (4→5) exactly where production bleeds | `logs/research-exp05-20260705.log` |
| S5 | Physical-invariant ranking works: F0/pitch correctly ranks LAST (0.11) — the metric measures what it claims | `logs/research-exp07-20260705.log` |
| S6 | NOVEL insight: useful motion is **TIME-LOCALIZED** (F2-onset-slope Fisher 1.61) — ALL whole-clip motion aggregates rank near bottom. Convergent with F015 from a fully independent method | `logs/research-exp07-20260705.log` |
| S7 | Anti-invariants actively HURT: ALL-15 features = 51% (worst); +pitch = −12pts. Feature selection is real | `logs/research-exp08/exp10-20260705.log` |
| S8 | **ENERGY-WEIGHTED formant means EDGED the champion: 69.4% vs 65.3%** (first thing to beat formant-5; +2 clips = within noise but theoretically sound -> CANDIDATE, needs confirmation). Frames are not equally important; voiced frames should vote more | `logs/research-exp12-20260705.log` |
| S9 | Trajectory geometry (smoothed-spline) is LETTER-SPECIFIC: drives I 3/7→7/7 when added (dynamics carry the moving vowel); `straightness` = the one useful curve invariant (Fisher 0.64). Smoothed curvature ≫ exp06 noisy, but still a weak carrier (0.33) | `logs/research-exp12-20260705.log` |
| S14 | CLEAN (exp18): confound RESOLVED (PLAIN=69.4% reproduces exp16 exactly; exp17's 57% was cubic-smoothing). **Bandwidth-weighting IMPROVES formant-DTW 69.4→81.6% — bootstrap (exp19) P(>0)=0.973, 95%CI [+0.0,+24.5] = strong but CI grazes 0.** Confidence-in-DTW (advisor #2) is the lever: exp15's 1/B in the AVERAGE barely helped; inside DTW it's the win. BW+DERIV 77.6<BW 81.6 (advisor #4 combine refuted). Within-rep margin flat (borderline-flips, valid); the CROSS-rep margin claim (vs MFCC) RETRACTED (different DTW units, advisor) | `logs/research-exp18/exp19-20260705.log` |
| S16 | **COMPLEMENTARITY QUANTIFIED + fusion plausible (exp20).** McNemar exact p=0.774 formally confirms BW≈MFCC TIE. Q-stat 0.58 (moderate complementarity), double-fault 8%, **ORACLE ceiling 91.8%** (real headroom). On 13 disagreements the more-confident system is right 69% -> confidence-fusion plausible; a trivial confidence-pick = 85.7% (>both singles). CAVEAT: +2 clips vs BW = within noise at n=49 (needs bootstrap); z-margin peeked at test (needs train-calibration). Promising, NOT established -> justifies building a proper fusion next | `logs/research-exp20-20260705.log` |
| S15 | **BW-formant and MFCC-DTW are a STATISTICAL TIE, and ERROR-COMPLEMENTARY (exp19).** "BW beats MFCC" NOT established: BW-MFCC +4pts but 95%CI [-10.2,+18.4], P(>0)=0.67 (2-clip diff = noise) -> RETRACTED. BUT they get DIFFERENT clips right (BW-right/MFCC-wrong=6; MFCC-right/BW-wrong=5) -> a HYBRID/ensemble could beat both. BW gains spread across a/o/u/w/y (general, not one-letter artifact) | `logs/research-exp19-20260705.log` |
| S13 | **BANDWIDTH-WEIGHTED formant-DTW = 73.5%** (advisor #2, weight formants by 1/B inside DTW) — near MFCC-DTW (77.6%) using only 3 formants+bandwidth (1/8 the dims) at HIGHER margin (1.42 vs 1.09). Derivative-DTW (advisor #7) also helps (+10pts, velocity in alignment; distinct from exp06). **REVIVES the formant path — my "formants lose" (CP#3) was too pessimistic; that was NAÏVE unweighted DTW.** CONFOUND: exp17 cubic-smoothing over-smoothed the β=0 baseline (57% vs exp16's 69%) -> clean re-run = bandwidth-weighting on RAW frames (pre-registered) | `logs/research-exp17-20260705.log` |
| S12 | SEQUENCE model > static (advisor #1): FORMANT-TRAJ-DTW 69.4% > FORMANT-5 static 65.3% (+4pts, keeping temporal structure helps). BUT the same exp exposed MFCC-DTW (production) = 75.5% as the true champion (see MAJOR CORRECTION) -> formants win the static regime, lose the sequence regime to full-spectral MFCC | `logs/research-exp16-20260705.log` |
| S11 | **ENERGY-WEIGHTING is confirmed THE estimator** — the one robust win of the entire estimator/classifier search: ENERGY 69.4% > UNIFORM 63.3% (+6pts), and beats bandwidth/inverse-variance/E-over-B and both Mahalanobis variants. Simple+robust beats theory-optimal-but-input-hungry at this scale | `logs/research-exp15-20260705.log` |
| S10 | SCALE-INVARIANCE: LOG-FORMANT-DIFFERENTIALS more warp-robust than ABS at ~ZERO within-speaker cost (53.1%=53.1%). **CORRECTED by exp14 (full β-sweep): the "~4×" was a β-selection ARTIFACT** (exp13 used only β=0.85/1.18; 1.18 happens to help LOGDIFF). Full curve → LOGDIFF spread 31pts vs ABS 35pts = only MARGINALLY more robust; BOTH collapse under compression (β=0.7: 29% vs 18%). log-diff still the cross-speaker candidate, but the advantage is modest+directional, NOT 4×. Real verdict needs speaker #2 | `logs/research-exp13/exp14-20260705.log` |

## ❌ FAILURES / REFUTATIONS (equally valuable — never retry without new data)

| # | refuted idea | evidence (log) |
|---|---|---|
| F1 | "Raw LPC is physical so it should work" — **LPC-8 REFUTED** (41% single-session, 28.6% cross-session, collapsed across time) | `logs/research-bench/exp05` |
| F2 | exp01's invariance-RATIO metric — **dimensionality-confounded** (MFCC-2d "wins" by compressing); retracted, replaced by task metrics | `logs/research-exp02-20260705.log` |
| F3 | Generic motion features (dF, ddF as whole-clip aggregates) — ADD NOISE (removing curvature +10pts) | `logs/research-exp06-20260705.log` |
| F4 | Advisor's energy-weighted momentum (E·dF2) as the noise-robust motion fix — ranks near BOTTOM (0.16) | `logs/research-exp07-20260705.log` |
| F5 | Auto-generating a representation from top-Fisher features — 61.2% < hand design 65.3% | `logs/research-exp08-20260705.log` |
| F6 | Greedy forward selection — 59.2%, picked a known anti-invariant (energy), overfits even when peeking at test | `logs/research-exp09-20260705.log` |
| F7 | Adding residual/excitation to formant-5 (Fisher rank 3!) — FLAT 65.3%; marginal relevance ≠ complementary value (redundant with formants) | `logs/research-exp10-20260705.log` |
| F8 | Vocal-tract GEOMETRY (Kelly-Lochbaum tube: reflection coeffs / area ratios / LAR) — REFUTED same-speaker: REFLECTION-8 46.9%, LAR-8 42.9%, AREA-8 26.5% (all < formant-5 65.3%; area/LAR < MFCC). Same LPC info, worse-conditioned packaging; AREA cumulative-product amplifies noise. Physics correct, empirical claim false ON THIS DATA. **CAVEAT: cross-SPEAKER invariance (the actual thesis, LAR's historical use = vocal-tract-length normalization) is UNTESTED — 1 speaker; code kept for the 2nd-speaker re-test** | `logs/research-exp11-20260705.log` |
| F9 | PCA-scale-separation (advisor: "PC1≈scale, PC2≈identity") — REFUTED: cos(PC1,[1,1,1])=0.384; with 1 speaker there's NO scale variation for PCA to find -> PC1 is IDENTITY; dropping it crashed 53%→29%. Untestable at n=1 speaker by construction | `logs/research-exp14-20260705.log` |
| F10 | CLR "better mathematics" (advisor) — no empirical edge over LOGDIFF (spread 33 vs 31, ~tie). Pooled-Mahalanobis classifier = Euclidean 1-NN EXACTLY (53.1%=53.1%) -> the CLASSIFIER is NOT the bottleneck (refutes both advisors' classifier-wall hypothesis on this rep/data) | `logs/research-exp14-20260705.log` |
| F11 | (self) exp13's "log-diff ~4× scale-robust" — RETRACTED as a β-selection artifact; full β-sweep shows only marginal advantage (advisor-1's "don't average the asymmetry away" caught my over-claim) | `logs/research-exp14-20260705.log` |
| — | DEPRIORITIZED (evidence, not tested): advisor-2 inertial dA/dt — exp06(velocity/curvature of noisy tracks hurt)+exp11(area brittle)+exp12(whole-clip motion weak) triangulate that differentiating noisy LPC-derived quantities fails; d(area)/dt compounds it. Queued as a falsification only if wanted | — |
| F12 | ESTIMATOR alternatives to energy-weighting — ALL refuted: BW 67.3%, INVVAR(E/B², "statistically optimal") 65.3%, E/B 61.2%, all < ENERGY 69.4%. Theory-optimal inverse-variance assumes CLEAN σ; bandwidth is a NOISY σ-proxy and 1/B² amplifies it -> energy's robustness wins. Theory-optimal ≠ practice-optimal with noisy inputs + small n | `logs/research-exp15-20260705.log` |
| F13 | diagonal-Mahalanobis 67.3% < Euclidean 69.4% -> classifier confirmed NOT the bottleneck (3rd independent refutation: full-Maha exp14, diagonal-Maha exp15). Covariance from n≈14 adds more variance than it removes | `logs/research-exp15-20260705.log` |

## 📚 EXPERIMENT INDEX (all runnable, all foreground, all E:)
| exp | question | verdict |
|---|---|---|
| formant-probe | does physics separate Y/I better than MFCC? | YES (S1) |
| exp01 | invariance ratio 7 letters | superseded (F2 confound) |
| exp02 | dimensionality control | caught the confound (F2) |
| exp03 | task metric, matched dims | formant wins (S2) |
| exp04 | sensitivity — WHY | rate-invariance (S3) |
| exp05 | cross-session survival | **65.3%, field-grade (S4)** |
| exp06 | physics decomposition ablation | position+excitation carry; generic motion hurts (F3) |
| exp07 | Fisher invariant ranking | F2 king; pitch last; time-localization (S5,S6,F4) |
| exp08 | construct from top-Fisher | lost to hand design (F5) |
| exp09 | greedy forward selection | lost, unstable (F6) |
| exp10 | Fisher-guided hand-add + negative control | flat / control confirmed (S7,F7) |
| exp11 | vocal-tract geometry (tube model) | REFLECTION/LAR/AREA all lost same-speaker (F8); cross-speaker untested |
| exp12 | trajectory geometry + energy-weighting | EW 69.4% edges champion (S8, candidate); TRAJ helps I only (S9) |
| exp13 | scale-invariance / cross-speaker mechanism | log-diff more warp-robust (S10) — BUT "4×" retracted by exp14 |
| exp14 | scale geometry: CLR + PCA-scale-sep + β-curve + Mahalanobis | PCA-scale REFUTED (F9); CLR≈LOGDIFF, Mahalanobis=Euclidean (F10); "4×" retracted (F11); single-speaker proxy EXHAUSTED |
| exp15 | estimator quality (uniform/energy/bw/inv-var/Maha) | energy wins (S11); bw/inv-var/Maha refuted (F12/F13); estimator NOT the bottleneck |
| exp16 | DTW on formant trajectories (SEQUENCE model) | sequences>points +4 (S12); **EXPOSED MFCC-DTW=75.5% as TRUE champion** — formant work was vs a strawman mean-pool baseline (MAJOR CORRECTION) |
| exp17 | derivative-DTW + bandwidth-weighted DTW | bandwidth-weighted 73.5% (but cubic-smoothing confound); derivative helps +10 |
| exp18 | CONTROLLED (raw frames): PLAIN/BW/DERIV/BW+DERIV/MFCC + margin dist | CONFOUND RESOLVED (PLAIN=69.4=exp16); BW-formant 81.6% (S14) |
| exp19 | paired BOOTSTRAP + per-clip/per-letter attribution | **BW-PLAIN real (P=0.97); BW-MFCC NOT established (P=0.67, TIE) — "beats production" RETRACTED; BW⊥MFCC error-complementary → HYBRID (S15)** |
| exp20 | complementarity + McNemar + fusion plausibility | McNemar p=0.77 (tie confirmed); Q=0.58, oracle 91.8%; confidence-pick 85.7% PLAUSIBLE (needs bootstrap+train-calib) (S16) |
| exp21 | train-calibrated fusion + bootstrap | fusion 85.7% (clean, no test-peek); +4 vs BW NOT significant (CI [-4,+12], P=0.78) → promising, sub-significant (S17) |
| **FROZEN_BENCHMARK.md** | **immutable eval v1** | split pinned (train 105511 / test 122553, n=49) + 5 metrics; exp18-21 immutable; new methods plug in READ-ONLY |
| bench.py | standing competition harness | MFCC/FORMANT/LPC registered; TODO: add MFCC-DTW (true baseline 75.5%) + FORMANT-TRAJ-DTW |

## 🔒 BINDING RULES (from CHARTER, restated so this file is self-contained)
- Isolation: reads `eval/v2_raw` + frozen primitives READ-ONLY; writes nothing production; production never imports research.
- Claims stay narrow: "on THIS speaker, across TWO sessions" — speaker/mic/room invariance UNTESTED.
- Admission rule: no new representation until the current winner is explained (4 questions).
- Fisher ranking = NEGATIVE screen only (what to avoid), never a positive generator.
- All perturbations labeled as proxies (Gaussian-noise ≠ noise; resample ≠ slow speech).
- Fast foreground runs only; logs to E:; no Monitor/background/C:.

## 🏁 SINGLE-SPEAKER RESEARCH PHASE COMPLETE (CP#2, 2026-07-05) — all 3 axes exhausted
Probed every layer of the within-speaker pipeline; the champion survived all of it:
| axis | explored | verdict |
|---|---|---|
| REPRESENTATION | MFCC, formant, LPC, tube-geometry, trajectory, CLR, ratios, log-diff | **formant-5 wins**; 8+ refuted |
| ESTIMATOR | uniform, energy, bandwidth, inverse-variance, E/B | **energy wins**; rest refuted (F12) |
| CLASSIFIER | Euclidean 1-NN, full-Mahalanobis, diagonal-Mahalanobis | **Euclidean wins**; Maha refuted ×2 (F13) |
**CHAMPION = formant-5, energy-weighted means, 69.4% cross-session** (+6pts over uniform = the one robust
gain). **Every remaining lever is DATA, not math.** 15 experiments; framework refuted ~11 ideas incl. 2 of
my own claims. RECURRING LESSON: theory-optimal methods (inverse-variance, Mahalanobis) LOSE to simple
robust ones (energy, Euclidean) because their optimality assumes clean inputs / large n we don't have.
SPEAKER-2 TOOLKIT (advisor-B, logged, ready, gated on data): VTLN bilinear frequency warp
`z_warp=(z-α)/(1-αz)`; Orthogonal Procrustes centroid alignment `R=argmin‖X_A − X_B Ω‖, ΩᵀΩ=I`.
AUTOPSY of the wall (advisor-B, correct): Σ_total = Σ_phonetic + Σ_anatomical; at 1 speaker Σ_anatomical=0
so PC1 must be phonetic (explains F9); real speaker anatomy is non-uniform (explains the asymmetric warp).

## ⛔ SINGLE-SPEAKER PROXY WELL IS DRY (2026-07-05, after exp13/14)
Cross-speaker invariance is UNTESTABLE with 1 speaker: PCA-scale needs scale variation that doesn't exist
in the data (F9); the resample warp is asymmetric and MISLED us (it produced my retracted "4×", F11);
log-normalization helps only marginally (S10 corrected). Candidates (LOGDIFF, CLR) are BUILT and pre-tested.
**Further single-speaker scale proxies now have NEGATIVE expected value (self-deception risk). HARD-GATE all
cross-speaker work on real speaker #2 data.** This is the disciplined stop, evidence-forced.

## 🎯 NEXT STEPS (in required order — data before cleverness)
1. **More same-speaker sessions** (target 3-5 full-letter days; capture = `run_benchmark.ps1 --db baby_state_learn.db --save-raw eval/v2_raw a e i o u w y`). Each new session -> re-run exp05 -> append the north-star row above.
2. **Second speaker** (the speaker-invariance frontier — first data that tests "universal"). **READY when it
   arrives: test LOG-FORMANT-DIFFERENTIALS vs FORMANT-5 head-to-head** (exp13 pre-validated the mechanism in
   proxy: log-diff ~4× more scale-robust at ~0 within-speaker cost). Also re-test tube-geometry (F8) here.
   Capture a 2nd person: `run_benchmark.ps1 --db baby_state_learn.db --save-raw eval/v2_raw_spk2 a e i o u w y`
   (SEPARATE dir to keep speaker sets clean).
3. **Richer evaluators**: confusion localization per representation; REAL noise recordings; real slow/fast speech (not resampled).
4. **Only then**: noise-robust representation FAMILY (GFCC/PNCC/scattering/modulation — a category, no pre-crowned winner).
5. Open research question on file: WHY does formant rescue U specifically (1/7 -> 6/7)?
6. **Re-test vocal-tract GEOMETRY (exp11) the day speaker #2 exists** — its claimed advantage is
   cross-SPEAKER normalization (untested at n=1); refuted only same-speaker so far.

---
## CHECKPOINT LOG (append-only)
- **CP#1 2026-07-05:** foundation checkpoint — champion formant-5 @ 65.3% x-session; bench operational;
  7 successes, 7 refutations recorded; constraint = data. (this file created)
- **CP#1.1 2026-07-05:** +exp11 vocal-tract geometry (tube model) REFUTED same-speaker (F8); champion
  formant-5 unchanged and now stands over 8 refuted alternatives. Cross-speaker geometry re-test queued
  for speaker #2. Progress monitor: north-star still 65.3% (no new data session yet -> flat, as expected).
- **CP#1.2 2026-07-05:** +exp12 trajectory geometry. **NORTH-STAR MOVED (first time): FORMANT-5-EW
  (energy-weighted) = 69.4%, edging formant-5 65.3%** — but +2 clips = within noise -> logged as a
  CANDIDATE needing confirmation, NOT crowned (honest monitoring: the number rose, the evidence is not yet
  strong enough to call it progress). Trajectory geometry = letter-specific (helps I). Confirming EW is now
  the top reason to capture more sessions -> ties directly to the data-first roadmap.
- **CP#1.3 2026-07-05:** +exp13 scale-invariance. Cross-speaker MECHANISM supported in proxy: log-formant-
  differentials ~4× more VTL-warp-robust than absolute formants at ~0 within-speaker cost (S10). Gives us a
  READY cross-speaker candidate (log-diff) BEFORE speaker #2 exists. Advisor-B's mechanism validated (proxy);
  my within-speaker-cost concern refuted; my non-uniform-warp critique confirmed (asymmetric result). Real
  verdict still gated on a 2nd speaker. North-star within-speaker unchanged (EW 69.4% candidate).
- **CP#9 2026-07-05 — PHASE I DECLARED COMPLETE (consolidation, NO new experiment):** per advisor, resisted
  exp22 and closed the work package. Added to the frozen benchmark: ASSUMPTIONS table (#7), the INSTRUMENT
  rule (algorithm consumes benchmark, benchmark never consumes results; changes => v2 not v1.1), LEVEL-1 vs
  LEVEL-2 uncertainty scope (#3: all current CIs are within-one-session-pair; across-session unmeasured),
  oracle reworded as THEORETICAL-ceiling-under-perfect-selector (#4). Wrote the 6-phase scientific narrative
  + opened PHASE II "Generalization & Estimation Robustness" (A session-bootstrap, B pole-tracking [stronger
  rationale: confidence-consistency], C calibrated fusion on more data, D speaker #2 -> benchmark v2). Clean
  boundary between "works on one speaker" and "survives new speakers/sessions". Log is now a DECISION log
  (question->evidence->decision->confidence), not an experiment dump.
- **CP#8 2026-07-05 — BENCHMARK FROZEN + fusion honestly closed:** +exp21 (train-calibrated fusion) = 85.7%
  SAME as exp20's test-peeked number -> not a peeking artifact; but +4 vs BW NOT significant (CI [-4,+12],
  P=0.78) -> promising, sub-significant, captures ~40% of oracle headroom. **FROZEN_BENCHMARK.md created**
  (advisor's #1 rec): split + 5 metrics pinned, exp18-21 immutable, new methods consume READ-ONLY (prevents
  the exp16↔17-style drift). Added FOUR-LAYER model (3/4 open layers = uncertainty, not features) + CONFIDENCE
  column to the knowledge map (guards promising≠established; all confidences ≤Medium-High at n=49/1-speaker).
  This is a consolidation turn per advisor: freeze + organize, resist exp22-new-descriptors. Roadmap: A
  validation [freeze done] -> B pole-tracking -> C calibrated fusion on more data -> D speaker #2.
- **CP#7 2026-07-05 — complementarity quantified; fusion is the justified next build:** +exp20. McNemar
  p=0.77 formally confirms the BW≈MFCC tie. Complementarity moderate (Q=0.58) but real: double-fault 8%,
  oracle ceiling 91.8%, and on disagreements the more-confident system wins 69% -> confidence-fusion is
  plausible; a trivial confidence-pick already = 85.7% (>both singles, but +2 clips = needs bootstrap +
  train-calibration). Added the KNOWLEDGE MAP (questions/status/evidence) and noted the DISCIPLINE SHIFT
  (feature-engineering -> statistical signal processing) per advisor. Ordering honored: measured before
  building the hybrid. Next: train-calibrated confidence fusion + bootstrap; pole-tracking; speaker #2.
- **CP#6 2026-07-05 — "BEATS PRODUCTION" RETRACTED; it's a TIE + a HYBRID opening:** +exp19 paired bootstrap.
  BW-PLAIN improvement REAL (P=0.973, CI grazes 0); **BW-MFCC NOT established (P=0.67, CI [-10,+18]) -> the
  81.6 vs 77.6 is a 2-clip statistical TIE; "formant beats production" (CP#5) retracted.** BW gains spread
  across a/o/u/w/y (general). KEY NEW finding: BW and MFCC are ERROR-COMPLEMENTARY (trade 6 vs 5 different
  clips) -> HYBRID is the promising direction. Also retracted the CP#5 cross-rep margin claim (different DTW
  units, advisor). Discipline note: advisor's "do not claim victory" flag + bootstrap caught my CP#5
  over-claim within one turn — the pattern of the whole track (measure, then retract when the stat doesn't hold).
- **CP#5 2026-07-05 — FORMANT BEATS PRODUCTION (fragilely) + confound resolved:** +exp18 (controlled, raw
  frames). PLAIN=69.4% reproduces exp16 EXACTLY -> exp17's 57% was cubic-smoothing (advisor #1 resolved).
  **Bandwidth-weighted formant-DTW = 81.6% BEATS MFCC-DTW 77.6% at 3 dims — first V2 rep to beat production,
  overturning CP#3's "nothing beats production."** BUT advisor #7's margin test is decisive: the gain is
  BORDERLINE-FLIPS (meanΔ flat 0.09→0.11 despite +12% acc; 38/49 borderline vs MFCC 3/49) -> FRAGILE, likely
  won't replicate as well as MFCC's huge margins -> NOT crowned, replication-pending. The KEY mechanism:
  confidence (1/B) belongs in the DTW LOCAL COST, not the global average (exp15 vs exp18). Next: replicate
  on speaker#1 session #3 + speaker#2; consider pole-tracking (Hungarian) as the next estimation fix.
- **CP#4 2026-07-05 — FORMANT PATH REVIVED (advisor correction to my CP#3 pessimism):** +exp17. The exp16
  "formants lose" was NAÏVE unweighted DTW. **Bandwidth-weighted formant-DTW (weight formants by 1/B inside
  the alignment) = 73.5%, ≈ MFCC-DTW 77.6% using 3 formants+bandwidth (1/8 dims) at HIGHER margin (1.42 vs
  1.09)** (S13). Derivative-DTW (smoothed velocity in the cost) also helps +10 (distinct from exp06). The
  exp16 MFCC>formant gap was CAPACITY, not model — and even the capacity gap mostly closes with confidence
  weighting. Formant value proposition (efficient/interpretable/high-margin/robust) is real; strong hybrid
  ingredient. Confound: exp17 cubic-smoothing over-smoothed the baseline -> clean re-run (bw-weighting on
  raw frames) pre-registered. Lesson: don't judge a representation on a naïve matcher.
- **CP#3 2026-07-05 — THE STRAWMAN CORRECTION (most important turn):** +exp16 DTW-on-trajectories. Sequence
  model > static (S12), BUT the honest bomb: **MFCC-DTW (the shipped V1) = 75.5% cross-session, BEATING the
  formant champion (69.4%).** The entire V2 formant search had compared vs MFCC-*mean-pool* (57.1%, a
  strawman); the real baseline (MFCC-DTW) was never in the bench. Formants win STATIC, lose to full-spectral
  MFCC once temporal sequence is kept. **V2 bar reset 57%→75.5%; no V2 rep beats production yet.** "Phase
  complete" (CP#2) was for the STATIC pipeline only; the sequence axis was the real gap, and testing it
  dethroned the formant champion. Framework's highest-value act: caught a strawman baseline before we
  shipped a downgrade. Formants retain value (margin 1.43>1.09, robustness, interpretability) -> V2 = HYBRID
  or noise/cross-speaker niche, not a straight MFCC replacement.
- **CP#2 2026-07-05 — SINGLE-SPEAKER PHASE COMPLETE (STATIC pipeline):** +exp15 estimator quality. Energy-weighting confirmed
  THE estimator (S11); bandwidth/inverse-variance/Mahalanobis all refuted (F12/F13). **All 3 pipeline axes
  (representation/estimator/classifier) now exhausted single-speaker; champion = formant-5 energy-weighted
  69.4%; only remaining lever = DATA.** Advisor-B autopsy + Speaker-2 toolkit (VTLN warp, Procrustes) logged.
  Recurring lesson crystallized: theory-optimal loses to simple-robust at small n / noisy inputs. Clean stop.
- **CP#1.4 2026-07-05:** +exp14 scale geometry — a REFUTATION-heavy turn. PCA-scale-separation REFUTED (F9,
  untestable at 1 speaker); CLR no edge over LOGDIFF + Mahalanobis=Euclidean → classifier not the bottleneck
  (F10); **exp13's "4×" RETRACTED as a β-selection artifact (F11)** — full β-sweep shows only marginal scale
  advantage. Meta-conclusion: **single-speaker proxy well is DRY; hard-gate cross-speaker on speaker #2.**
  Framework refuted 3 advisor ideas + 1 of my own claims in one turn = epistemic engine working. North-star
  unchanged (EW 69.4% candidate). Advisor-2 inertial dA/dt deprioritized on prior evidence (not tested).
