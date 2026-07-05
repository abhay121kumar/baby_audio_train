# F015 — Y("why") steals I("eye"): shared /aɪ/ body outweighs the /w/ onset in whole-clip DTW
**Status:** OPEN — representation limit (V2). Y deferred from Phase 1; W adopts, R re-enroll.
**Found:** 2026-07-03, Phase-1 R/W/Y benchmark + joint gate + DTW onset audit.

> **REFINED 2026-07-04 (advisor pushback accepted; `.tmp/v2_where_lost.py` on new Y/I raw captures).** The
> title's "body outweighs onset in whole-clip **DTW**" over-attributes to the matcher. New diagnostic:
> representation-only (mean-pool, NO alignment) separates 2-way Y/I EXACTLY as well as DTW (both 85.7%), so
> **on this dataset DTW is not the limiting factor — the evidence points at the MFCC REPRESENTATION**
> (single session/speaker; not a universal claim about DTW). Confirmed: discrimination is
> front-loaded (onset+mid ~86%, coda=chance), Y is MULTIMODAL (mean Y<->Y 27.4 > Y<->I 24.4; 2-means 4/3), and
> Y overlaps I *and* O in the full pool. So F015 is a REPRESENTATION+multimodality limit, not specifically a
> DTW-frame-weighting one. All new numbers are n=7 single-session -> directional (2nd session needed).
>
> **2nd REFINEMENT (2026-07-04 held-out, `.tmp/v2_heldout_yi.py`): the mean-pool==DTW equality was a
> SAME-SESSION ARTIFACT.** Cross-session 2-way: DTW 92.9/85.7% vs mean-pool 42.9/64.3% — **temporal
> alignment IS essential across sessions** (durations vary 0.20-0.78s; pooling collapses). The "not a DTW
> limit" statement stands only within-session. ALSO: with s1's raw Y clips as templates, cross-session Y
> recall = 5/7, I safety 6/7, golden steals 1/100 (vs 8 in the Phase-1 same-day gate) -> **Y on V1's engine
> is closer to adoptable than this record's original verdict; a real staged enrollment + joint gate on a
> different day is the fair test.** (Multimodality re-read: the manifold work shows a CONTINUOUS
> duration-correlated axis rather than discrete modes; "2 clusters" was the small-n view of a continuum.)

## Symptom
Adding Y to the pool dropped the vowel golden 100/105 -> 90/105; drop-one showed **Y steals 8 I-clips**
(R steals 2; W steals 0). Y benchmark itself = 3/7.

## Evidence (DTW alignment audit, `.tmp/dtw_onset_audit.py`, on the STORED MFCC — Rule 30, no raw audio)
Per-frame local cost along the optimal DTW path, split into query ONSET (first 20% of frames) vs BODY:
- **Y_LOW (37 frames, heard I):** DTW->I 19.8 (onset-cost 54.1, body-cost 33.0) vs DTW->own-Y 21.3 (onset 38.9,
  body 36.3). **The /w/ onset (7 frames) correctly PREFERS Y (38.9 < 54.1) — onset info is present, not
  chopped. But the /aɪ/ body (30 frames) PREFERS I (33.0 < 36.3).** DTW sums over the path + length-normalizes
  (`d/(n+m)`), so 30 body frames outweigh 7 onset frames -> I wins.
- Segmentation did NOT remove the onset (it survived, 7 frames); the 0.9s cap did NOT truncate (37 frames
  ~0.74s < 0.9s). So it is NOT a capture/segmentation bug.

## Root cause
"why" = /w/+/aɪ/; its vowel body IS I's /aɪ/. Whole-clip MFCC+DTW weights every frame; the discriminative
onset is a low-weight minority (~19% of frames), the shared vowel body the majority. Nearest-template
therefore prefers I. Same class as F010/F011 (spoken letter-names share a vowel; the ee-family problem).

## GENERAL PRINCIPLE (the real lesson — predicts future failures)
The shared /aɪ/ body outweighs the /w/ onset **because the discriminative information is temporally
LOCALIZED (Y's cue = first ~20% of frames) while whole-clip DTW assumes NEAR-UNIFORM frame importance
(it averages cost over the whole path).** Vowels put their identity in the middle 60-80% (many frames) ->
DTW works. Onset/burst-discriminated letters put identity in a short localized region (few frames) -> DTW
drowns it. **This predicts the SAME failure for: Q vs U ("cue"/"you", onset /kj/), the entire /iː/ E-set
(B/C/D/G/P/T/V/Z — onset consonant + shared /iː/), and possibly H vs A.** Any letter whose distinguishing
cue is a short localized onset/burst is NOT a whole-clip-DTW problem -> representation track (onset/coda
weighting, frame-importance weighting, formant/burst features, or a small neural embedding).

## Why it is NOT tunable (the honest answer to "solvable with current MFCC+DTW?")
NO for Y-class. More templates can't help — the body dominates regardless. Confidence/margin rejection
can't help — Y->I often at healthy margin (body genuinely closer). Only a representation change fixes it:
onset/coda weighting, formant-aware features, or a small neural embedding = V2. (Contrast W: distinct nucleus,
MFCC+DTW sufficient, 7/7 + 0 steals. Contrast R: thin-margin near-tie everywhere, template/clipping, fixable.)

## Decision
- **Y -> Phase 2 / representation research** (do NOT adopt; would corrupt I — proven by the golden gate).
- **W -> adopt** (clean). **R -> re-enroll** (avoid the clipped loud rendition; 7/21 captures saturated at
  peak>=0.99 from gain=5xclip) then re-benchmark; adopt only if >=6/7 & 0 golden regressions.

## Lesson
The joint-pool gate detected a regression INVISIBLE to isolated benchmarking (Y benchmarks "ok-ish" alone but
silently breaks I). And DTW-path onset/body cost-splitting is the tool that distinguishes a STRUCTURAL
shared-nucleus failure (Y, defer) from a NOISE/template failure (R, re-enroll) — measure, don't guess.

## V2-A (weighted DTW) REFUTED offline (2026-07-03, `.tmp/weighted_dtw_v2a.py`, stored MFCC, no mic)
Onset-weighted DTW (query onset first-20% x W): W=1x Y->I,R->I (baseline); **W=2x AND W=3x STILL Y->I, R->I
(0/5 new-letter cases flipped)** — weighting only scales distances, doesn't change the winner, because the
7-frame onset can't overturn the 30-frame shared body even tripled (would need an extreme weight that wrecks
vowels; vowels held 6/7 at 3x but Y/R never flipped). **Consistent with F011's coda-emphasis refutation:
DTW weighting/cropping tweaks do NOT solve the temporally-localized-discriminator problem.** => the fix is
REPRESENTATION (consonant-aware features: ZCR / spectral centroid / burst energy / formants, or a small neural
embedding), NOT a DTW tweak. Cannot be tested on stored data (Rule 30: MFCC-only, no raw audio) -> V2 needs a
NEW capture campaign = a genuine research phase, not a cheap patch.

## Recurrence watch
Any new letter whose NAME shares a nucleus with an enrolled token (the /aɪ/, /iː/, /ɛ/ families) will hit
this. Route such letters to the representation track, not Phase-1 whole-clip DTW. Do NOT retry DTW-weighting
(V2-A) or coda/delta-boundary emphasis (F011) — both refuted; V2 = new features/representation only.
