# NEXA A→Z Alphabet Roadmap v1 — phase-wise, evidence-gated (2026-07-03)

> Goal: grow the recognizer from 5 vowels to all 26 letters WITHOUT ever breaking the working engine.
> Organized by ACOUSTIC DIFFICULTY, not alphabet order. Every phase = probe -> joint-pool gates -> adopt ->
> save learning (success AND failure) -> only then next phase. Open decisions marked [Q1..Q4] at the end.

## 0. Non-negotiables (from the failure record — binding on every phase)
- **Rule 13:** frozen v3 vowel recognizer + `baby_state.db` are NEVER edited. All new work = isolated code
  paths + isolated/staging DBs. Frozen primitives reused READ-ONLY.
- **Rule 14 (preprocessing-contract invariance):** all tokens share ONE runtime front-end. Any front-end
  change (e.g., longer capture for multisyllabic names) is a contract event -> paired same-audio control
  re-validating the vowels (the F012 method) BEFORE adoption.
- **F008/F010 (vacuum trap):** every new letter is judged on the FULL JOINT POOL (all enrolled tokens +
  golden_v1 + hardset + the new phase's frozen clips) — never a 2-token vacuum.
- **F011 dead paths (do NOT retry):** naive multi-prototype pooling of vowel-bearing name-forms;
  delta-boundary coda emphasis; keep-C0-26D as a cheap fix.
- **Measure-first:** each phase opens with an ISOLATED probe with success criteria stated UPFRONT.
- **Learning stays gated:** v1 continual learning (G1-G5) extends to each newly adopted letter; G2 vocab
  list grows per phase; CW rate is the standing health metric as vocab grows.

## 1. The acoustic map of A-Z (letter NAMES, grouped by shared vowel nucleus)
| Nucleus | Letters | Discriminator | Difficulty (evidence) |
|---|---|---|---|
| /eɪ/ "ay" | **A✓**, H("aitch"), J("jay"), K("kay") | onset ∅/h/dʒ/k | MEDIUM |
| /iː/ "ee" | **E✓**, B,C,D,G,P,T,V,Z | onset only | **HARDEST** — the classic ASR "E-set" (F010/F011 proven) |
| /ɛ/ "eh" | F,L,M,N,S,X | coda | HARD — M/N/S/F probe = 43-54% LOO on current features |
| /aɪ/ "eye" | **I✓**, Y("why") | onset /w/ | EASY-ISH pair |
| /oʊ/ | **O✓** | — | done |
| /uː/ | **U✓**, Q("cue"), W("double-u") | Q: onset /kj/; W: 3 syllables | W easy; Q = U-collision risk |
| /ɑːr/ | R("ar") | unique nucleus | EASY (globally distinct) |

Key insight: cross-family discrimination is vowel-driven (PROVEN strong, ~96%); within-family needs consonant
cues (PROVEN weak on current features). So phases climb the family ladder.

## 2. Phases
**Phase 0 — infra (no new letters):**
- `eval_joint` harness: score the FULL pool (all enrolled + phase clips) — productionize the
  `.tmp/xtoken_interference.py` pattern into `scripts/` (the F010 test as a standing gate).
- Per-phase golden freezing procedure (7-style benchmark `--dump-all` -> frozen labeled clips).
- Reject-threshold measurement per new letter class (reject=25 was calibrated vowel-vs-garbage; new letters
  need their own accept/reject evidence — measured in each probe, NOT tuned globally).

**Phase 1 — globally distinct: R, W (+Y) [Q1]:** the engine's sweet spot (strategy doc: distinct tokens).
- RISK ITEM (measure first): "double-u" duration vs the frozen `MAX_SPEECH_S=0.9s` cap — if truncated,
  that's a Rule-14 contract event (see §0), not a quiet tweak.
- Expected: PASS on current engine. If even these fail -> engine boundary is closer than believed -> STOP.

**Phase 2 — single-contrast pairs: Y vs I ("why"/"eye"), Q vs U ("cue"/"you"):** minimal pairs where ONE
onset consonant separates within a shared nucleus. First controlled test of onset discrimination.

**Phase 3 — /eɪ/ family: J, K, H (joined with locked A):** 4-way within-family. H's "aitch" coda /tʃ/ helps.
(Run #: H already observed REJECTED at 29.6 once + swallowed-as-A once — mixed prior.)

**Phase 4 — /ɛ/ family: F, L, M, N, S, X — GATED BEHIND THE REPRESENTATION TRACK (§3) [Q2].**
Coda-discriminated 6-way; current features proven inadequate (43-54%).

**Phase 5 — /iː/ E-set: B, C, D, G, P, T, V, Z — LAST.** Onset-discriminated 9-way (incl. locked E). The
hardest problem in isolated-letter ASR; requires Phase-4's representation results + possibly more.

**After Phase 3 (if gates pass): 12 letters on the current engine** (A E I O U + R W Y Q J K H).
Phases 4-5 = the remaining 14, needing new representation. Honest expectation: Phase 4-5 is a vowel-sized
(or bigger) investigation — do not promise it on the current engine.

## 3. Representation track (parallel R&D; feeds Phases 4-5)
Per F011 (config boundary, not engine-class impossibility): NEW captures (Rule 30 — old audio not stored) with
consonant-aware features — keep/restore energy for consonants, ZCR, spectral centroid, high-frequency band
energy, LPC/formant/anti-formant; possibly onset-weighted alignment. Architecture options (decide on DATA):
- (a) one global feature-set v4 (clean but forces re-validation of everything — high blast radius);
- (b) coarse nucleus-family routing -> family-specific features/recognizers (F011: fixes cross-family
  interference; within-family still needs the features to work). Routing on the nucleus is a far easier
  classification than per-letter (NOT the rejected circular router).
Judged ONLY on the full joint pool. Neural/aligner = last resort (F011 wording).
Multi-form tokens (M="em" AND "mmm"): NAME-forms are primary (users spell with names); phoneme forms
deferred [Q3].

## 4. Per-phase protocol (identical every phase — the gate sequence)
1. **PROBE (isolated):** own DB + own log + own scripts; enroll 7 styles/letter; LOO separability +
   per-letter accept/reject distances. Success criteria UPFRONT: **PASS >=90%** new-letter first-pass ·
   SOFT-FAIL 70-90% (tune within phase, no global changes) · HARD-FAIL <70% (STOP; write the F-record;
   move those letters to the representation track).
2. **JOINT interference gate (the F010 test):** add the new letters' templates to the full pool -> golden_v1
   must stay 100/105, hardset intact, no existing token's clips stolen, new letters >=90% on their own
   frozen clips.
3. **ADOPT into the LIVING memory** (learn-DB lineage; `baby_state.db` stays the frozen v3 reference
   forever) [Q4]. Snapshot the DB before adoption (per-phase rollback = delete/restore one file).
4. **LIVE validation:** 7-style benchmark (canonical measurement format) + autonomous-loop sessions
   (`--learn`), typed verification. Rule 8: live test before "done".
5. **SAVE learning:** phase report .md (numbers + log paths), new/updated F-records for every failure mode,
   CLAUDE.md status, hardset grows with the phase's live failures.
6. **HEALTH METRICS carried across phases:** confident-wrong rate (the learning-safety number), per-family
   confusion matrix, golden+hardset trend, template counts (G5 caps).

## 5. Risk register
| Risk | Mechanism | Mitigation |
|---|---|---|
| New letters steal vowel queries | F010 interference (shared nuclei) | joint gate (step 2) EVERY phase |
| W truncated at 0.9s | frozen MAX_SPEECH_S | Phase-1 measurement; Rule-14 event if real |
| reject=25 wrong for new classes | calibrated vowel-vs-garbage only | per-probe distance evidence; per-class handling in the ISOLATED path if needed (never edit the frozen constant) |
| CW rate rises with vocab | more adjacent classes | standing CW metric; learning G4 already excludes high-margin CWs |
| Phase 4/5 stalls | representation R&D is hard | phases 1-3 deliver ~8-12 usable letters (hypothesis) regardless; the child is useful while research continues |
| Contract drift | any front-end change | Rule 14 paired control (the F012 method) |

## 6. Definition of "don't break the existing engine" (mechanical, checkable)
Every phase, before adoption: golden_v1 = 100/105 · hardset = all correct · full pytest suite green ·
frozen files byte-identical (Rule 13 list) · live vowel spot-check in the benchmark format. Any violation ->
phase rolls back (restore DB snapshot), failure recorded, plan revised.

## DECISIONS LOCKED (user + advisor, 2026-07-03)
- **[Q1] Phase-1 set = R, W, Y. Q deferred to Phase 2** (Q="cue" lives inside U-space; including it in P1
  would confound multi-token expansion vs onset discrimination vs U-collision — one change at a time).
  **Difficulty recalibration (advisor, accepted): W = MEDIUM, not easy** — "double-u" is 3 syllables with
  variable production ("double you" / "dub-yu" / "dabl-yu"), and it carries the 0.9s-cap risk item.
  Internal P1 ranking: R easy · Y easy-medium · W medium.
- **[Q2] YES — two-track split.** **PRODUCT TRACK:** phases 1-3 on the current engine; **"~12 letters" is a
  HYPOTHESIS, not a promise (realistic: 8-12)** — J/K/H/Q/W are unmeasured (W may exceed the cap, Q may
  collide with U, H was once swallowed by A). **RESEARCH TRACK (parallel, isolated, no production
  pressure):** representation R&D for the /ɛ/ family + E-set. Hard-family failures are R&D backlog, not
  product failures. Neither "attack hard first" (months with nothing deployable) nor "stop at 12" (F011
  proved the CONFIG fails, not that the problem is impossible).
- **[Q3] Letter NAMES ONLY in v1** (bee/em/why). One acoustic manifold per label — both-forms re-opens F010
  (e.g., "ess" lives near /ɛ/-family; "ssss" is high-frequency frication = different regions pooled under one
  label poisons nearest-template). Matches the product truth (humans spell with names). Phoneme forms +
  an alias/routing layer = v2, not now.
- **[Q4] Frozen root + living memory + snapshots + provenance.** `baby_state.db` = immutable v3 oracle
  FOREVER (Rule 13, the rollback/regression reference). `baby_state_learn.db` = the LIVING child (learned
  vowels + new letters + corrections); exactly ONE active DB. `snapshots/phaseN-*.db` per phase =
  history/rollback WITHOUT multiplying "active truth". ADD template PROVENANCE in the living DB
  (source / phase / reason / session / gate_result) so "why does X classify better now?" is answerable
  months later.

## DUAL GATE — every phase (advisor refinement, adopted)
- **Per-letter:** each NEW letter >= 90% first-pass on its own frozen clips.
- **Joint-pool (regression guard):** golden_v1 = 100/105 AND hardset all-correct AND **confident-wrong
  rate <= 1%**. CW is THE expansion metric — adding adjacent classes inflates CONFIDENT-WRONGS, not raw
  errors; CW<=1% is the learning-safety line. Any breach -> roll back (restore snapshot) + F-record + revise.

## How the big labs stay reliable/scalable/self-healing — and what we borrow (user directive)
- **Reliable:** frozen eval baselines you never train on (golden_v1) + a growing hard-example set from real
  failures (hardset, F014) = our "eval harness first" discipline, same as frontier eval suites.
- **Scalable:** don't relearn from scratch each phase — additive templates + a do-no-harm gate + snapshots
  (checkpoints) = continual learning without catastrophic forgetting (G3/G5).
- **Self-healing:** the loop's own mistakes -> gated corrections -> next-session improvement (PROVEN, F014).
  Every phase feeds its failures back into the hardset, so the system's weak spots become its next eval.
- **Don't repeat their pain:** no training-on-eval (golden frozen, disjoint from live candidates); no model
  collapse (G4 refuses garbage/high-margin-CW; never learn Nexa's own TTS); no silent regression (dual gate +
  snapshots + provenance answer "when did it break?").

## Immediate next action — Phase 1 (R, W, Y)
Build `scripts/letter_probe.py` (ISOLATED; generalizes `consonant_probe.py`): enroll R/W/Y 7 styles into a
STAGING DB (copy of the living DB), measure per-letter LOO + accept/reject distances + the JOINT-POOL gate
(golden 100/105, hardset, CW<=1%). **First check: is "double-u" truncated at MAX_SPEECH_S=0.9s?** (if yes ->
Rule-14 contract event, handle in the isolated path, re-validate vowels via paired control). PASS -> adopt
into living memory with provenance + phase snapshot; SOFT/HARD-FAIL -> F-record + (hard) hand to research track.
