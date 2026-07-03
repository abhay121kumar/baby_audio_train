# NEXA — strategy & roadmap (2026 Q3)

> Strategic snapshot derived from the vowel project + Step-0 (2026-07-03). Living doc — update as evidence
> changes. On E: (Rule 1). This is DIRECTION, not settled fact; every market claim is a hypothesis about
> where the moat pays, not a validated business result.

## Core asset (the moat) — NOT vowel recognition
The moat is the **local, teacher-guided, SAFE continual-ADAPTATION loop**:
`listen -> infer -> ask -> get corrected -> update`, on the edge, with a golden-gated safety check and
deterministic execution. **"The machine adapts to the human, not the human to the machine."** That is a
different category from cloud-scale, speaker-independent global ASR.

**A MOAT IS NOT A MARKET.** The loop is the *differentiator*; it only moves a business metric when attached to
a use case where **personalization BEATS commodity ASR** — i.e., where commodity ASR *fails*. For typical
users in normal conditions, personalization is a COST (training friction), and commodity (Whisper/Siri/Alexa,
free, speaker-independent, huge vocab) wins.

## V1 state + limits (2026-07-03)
- **V1 vowel recognizer: LOCKED/FROZEN** (Rules 11/13). 24-dim/v3 MFCC (C0 dropped), min-DTW, reject 25.
  Golden 100/105; live ~96% (floor 94%).
- **Autonomous capture: GREEN *within envelope*** (F012) — conditional on the 2B/2C trim in the live path
  (Rule 14). Without the trim: 80%. With it: 97.1%.
- **Ceiling:** adjacent-vowel overlap (A<->E, U<->O) = representational limit of whole-clip MFCC+DTW.
- **UNMEASURED** (hypotheses, not facts): other speakers (likely severe, maybe partial via formant structure),
  noise/low-SNR, different mic/channel, continuous/connected speech, far-field.
- **Alphabet letter-names / consonants: DEFERRED to V2** (F011 — whole-clip DTW can't separate the ee-family).

## Markets (ranked; moat = the loop, market = where commodity ASR fails)
| # | Market | Strength | Why |
|---|--------|----------|-----|
| 1 | **AAC / atypical speech** (dysarthria, ALS, CP, post-stroke) | **VERY HIGH** | Commodity ASR (speaker-independent, typical-speech-trained) FAILS; speaker-dependent continual adaptation is the moat. AAC devices $3k-15k, funded by insurance/Medicaid/schools. Pain = "can this person communicate / control their world at all." |
| 2 | Accent / underserved speakers | HIGH | Commodity underperforms; personalization helps. |
| 3 | Industrial deterministic command (single operator, small vocab, hands-busy) | MODERATE-HIGH | Blocker = noise robustness (not built). |
| 4 | Offline / privacy only | MODERATE (conditional) | Only a moat when combined with a commodity-fails case — on-device Whisper (whisper.cpp), Apple/Qualcomm on-device speech already cover *plain* offline. |
| 5 | Consumer command assistant | LOW | Commodity dominates; personalization = onboarding friction for typical users. |

## Strategic fork
- **PATH A — Research / digital child (the NEXA vision).** Build the adaptation loop. Best if invention /
  long-term moat is the goal. **Next milestone = Autonomous Loop v0 (below).**
- **PATH B — Commercial product.** Requires a **V2 engine** (whole-clip DTW ceiling proven — F011). Target =
  AAC / accessibility (market #1).

## V2 requirement (for full alphabet OR commercialization)
- New engine (attack REPRESENTATION first, F011): onset/coda weighting, formant-aware features, frame
  attention, HMM/phoneme-state, or a small neural acoustic embedding.
- Noise robustness at the front-end (required for real-world / industrial).
- Judge on the FULL golden pool — never a 2-token vacuum (F008/F010).

## Standing laws that outlive the project
- **Rule 14 — Preprocessing-Contract Invariance** (train/serve skew; F012 proof case).
- Measure-first; golden-gate; paired controls; 7-point on every root-cause claim; failure journal
  (F006 sample bias / F007 metric-without-provenance / F008 single-run attribution).

## Current decision (2026-07-03)
Next technical move = **PATH A, Autonomous Loop v0** — the smallest complete loop, **correction-LOGGING only,
NO continual learning yet** (validate latency / thread stability / correction UX / "does it feel alive" before
enabling any writes). Then **v1** = golden-gated continual learning. Commercialization (Path B / V2) is a
separate, later fork — revisit only if the target shifts from "digital child" to "accessibility product."

## MILESTONE UPDATE (2026-07-03, end of day) — the product kernel is PROVEN
Loop v0 (alive, verified, stable) AND v1 (golden-gated learning) are BUILT and validated. **Cross-session
learning demonstrated:** slow/quiet U failed 53% -> corrected -> 7 gated templates -> next session 100% (6/6),
A un-regressed, zero confident-wrongs, hardset 0/2 -> 2/2. "Correct her once, next time she understands" is
now an empirical fact for one failure family (F014 record). Next per roadmap A.1-A.3: accumulate more
cross-session failure families through natural use; efficiency metrics; growth bounded by G5.
