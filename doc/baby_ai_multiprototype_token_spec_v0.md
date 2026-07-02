# Multi-prototype token representation — ISOLATED SPEC v0 (design only, NO production code)

> Status: DESIGN SPEC. No code, no production change, no DB migration yet. Backward-compatibility with the
> LOCKED v3 vowel recognizer is a HARD requirement (CLAUDE.md Rule 11 / production isolation). Validated in
> the isolated consonant-probe path first; production integration only after a fricative/plosive run + a
> golden-gated eval.

## 1. Motivation (what actually justifies this)
NEXA must accept **every pronunciation form a user naturally produces for a letter** and map them all to ONE
semantic token (Rule 11: NEXA adapts to humans). Users say the same letter multiple ways — pure phoneme
("nnn"), letter-name ("en"), etc. — and all must resolve to token N.

**Honest evidentiary basis (do NOT overstate):** the M/N label-collapse runs prove these forms are *distinct
acoustic signals* (for N, largely because "en" has a vowel and "nnn" doesn't — a near-trivial separation, not
proof of subtle sub-structure). So the separability numbers are NOT the justification. The justification is
the **classification-DESIGN requirement** (multiple acoustic forms -> one semantic token). This design is
valid whether a token has 1, 2, or 3 forms.

## 2. Abstraction
```
semantic token (e.g. "n")            <- what recognition RETURNS (the letter)
   |- family "primary"  (or "phoneme"/"name"/discovered-cluster)   <- an acoustic form/variant
   |     |- templates [style/rendition variation within the family]
   |- family "name"
         |- templates [...]
```
Family COUNT is per-token (1..N), determined by enrollment data — NOT fixed by the architecture.

## 3. DB schema (ADDITIVE, backward-compatible)
Current `acoustic_memory`: (template_id, token_id, feature_type, feature_version, vector_blob, quality_score, role, created_ms).
- **Add one nullable column `family_id TEXT DEFAULT 'primary'`.** Existing rows (locked v3 vowels) become
  family='primary' automatically -> a single-family token -> identical behavior. No re-enroll, no data rewrite.
- `token_id` = semantic label (unchanged). `role` = style/rendition WITHIN a family (unchanged). `family_id`
  = the new acoustic-form grouping.
- `feature_version` unchanged (still v3 24-dim). This spec does NOT change features or the scorer.

## 4. Family assignment
- **v0 = EXPLICIT form enrollment:** enroll each known form as a family (e.g. token n, family 'phoneme' from
  "nnn" captures; family 'name' from "en" captures). Simple, controllable, matches what we already capture.
- **Future = DISCOVERED families:** cluster a token's templates into acoustic sub-families automatically
  (the parked vowel "Q6"). Deferred — needs the S/F data on typical family count first.

## 5. Enrollment flow (additive)
- Single-form token (all current vowels): enroll as today -> family='primary'. UNCHANGED.
- Multi-form token: per form, capture N styles/renditions -> store with that family_id. Multi-prototype = the
  union of all families' templates for that token.
- Faint-reject + per-form production-stability logging carry over (F009: pick the more-stable form per token;
  capture BOTH regardless).

## 6. Inference path (scorer UNCHANGED — this is the key point)
`min`-DTW already supports multiple prototypes per token. Recognition is unchanged in spirit:
```
for each token: score = min DTW(query, t) over ALL that token's templates (across ALL families)
winner token = argmin; accept if best <= reject_distance
```
- Returns the **semantic token** (the letter) — that's the product output.
- **Optional telemetry (debug):** also surface `matched_family` (which family's template won) + best distance.
  -> RecognitionResult gains an optional `matched_family: str | None` (None for single-family tokens =>
  backward-compatible; existing callers ignore it).
- NO change to the distance metric, the min-aggregation, or the reject logic.

## 7. Backward compatibility (hard requirement)
- Locked v3 vowel recognizer: every vowel is one family ('primary'), feature v3 24-dim, reject 25, min-DTW —
  byte-for-byte the same recognition. The `family_id` default + optional `matched_family` mean old code/DB and
  the golden eval keep working with zero change. No re-enroll. No feature-version bump.
- Rollout is OFF-by-default for existing tokens: multi-prototype only exists where multiple families were
  deliberately enrolled.

## 8. What this spec explicitly does NOT do
No scorer change, no feature change, no production DB migration, no touching the locked recognizer, no reject
recalibration. It is an ADDITIVE representation layer, to be built + validated in the ISOLATED probe path,
then golden-gated before any production integration.

## 9. 7-point (per Rule 11)
- **log proof:** M + N label-collapse supported under drift control (M 24d ratio1.56/LOO94%/drift0.53; N 24d ratio2.48/LOO100%/drift0.53) — BUT N separation is partly vowel-presence (acknowledged), so the design rests on the product requirement, not these numbers.
- **layer:** representation / enrollment / labeling (design). NOT scoring (min already multi-prototype).
- **confidence:** HIGH the abstraction is correct & generic; MEDIUM on family-COUNT per token (data-dependent).
- **assumptions:** users produce multiple forms per token that must map to one semantic token; min-DTW-over-all-templates suffices for inference (already true).
- **regression risk:** ZERO — spec only; when built, additive schema + default + optional field keep the locked recognizer identical.
- **dependency:** a fricative/plosive run informs family COUNT (not the architecture); production integration depends on a golden-gated eval.
- **tradeoff:** more templates/enrollment per multi-form token + a family column + slightly more DTW compute at inference, vs single-prototype simplicity.

## 9b. Validation + THREATS TO VALIDITY (corrected v0.1)
- **Coverage benefit (M+N vacuum, `.tmp/multiproto_eval.py`):** multi 97% vs single-family 75%/69% -> multi-
  prototype covers both forms. TRUE but on a 2-token task (chance 50%).
- **CAVEAT 1 -- same-session leakage:** templates + queries came from the SAME capture sessions (same room/mic/
  speaker-state, minutes apart) -> 97% is an OPTIMISTIC upper bound. Needs cross-session (different day) eval.
- **CAVEAT 2 -- two-token vacuum:** M-vs-N is chance-50%; production is ~26 tokens (chance ~3.8%) with dense
  confusions (B/D/P/T, S/F/X, the /E/-onset name family). 97% validates DIRECTION, not production readiness.
- **CAVEAT 3 -- strawman baseline:** the 75% "phoneme-only" was forced to classify name queries it had NO
  templates for -> it coin-flipped. So "75%->97%" is partly tautological (giving the answer key), not a pure win.
- **CROSS-TOKEN INTERFERENCE -- MEASURED, and it is REAL (`.tmp/xtoken_interference.py`):** adding M/N multi-
  prototypes to the real 105-clip vowel golden set dropped it **100/105 -> 95/105**; **em/en (vowel-bearing name
  forms) STOLE 5 previously-correct vowel queries (E x3, I x2, all -> N).** The M/N templates are cross-session
  (biases AGAINST stealing) yet still stole -> interference is real, likely UNDERSTATED, and would worsen at the
  full /E/-onset family scale. **=> RETRACTS the earlier "no cross-token harm" (that was a 2-token-vacuum artifact).**

## 9c. CONSEQUENCE -- do NOT build the naive shared-pool POC
Naive multi-prototype (dump all forms' whole-clip templates into one min-DTW pool) is SAFE for pure-phoneme
forms (mmm/nnn/sss -- no vowel) but INFLATES cross-token confusion for letter-NAME forms (em/en/ef/el... --
they embed a vowel that collides with vowel tokens + each other). This is the same "spoken letter names share a
vowel" problem as the ee-family; multi-prototype storage does NOT solve it and makes it worse. The design must
first handle name-forms' embedded vowel (consonant-region / onset-coda emphasis, or NOT pooling name-forms with
vowel tokens in a whole-clip metric). Build is BLOCKED on solving that. See doc/failures/F010.

## 10. Open questions (data-dependent, do NOT block this spec)
- How many families does a typical consonant have? (S/F run.)
- Explicit-form vs discovered-cluster families? (start explicit.)
- Do consonants need a different feature/reject than v3? (separate, production question — deferred.)
