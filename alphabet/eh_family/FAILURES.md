# /ɛ/ EH-FAMILY — FAILURES (living journal)
One entry per failure mode found on this track. Read before proposing a fix (don't re-litigate).

## F-EH-01 — /ɛ letters steal the two PRE-FRAGILE faint-slow-I golden clips (2026-07-05)
- **Symptom:** adding S, F, or L to living (a e i o u w y) drops the golden joint gate. S/F steal `r8_i_slow`;
  L steals both `r7_i_slow` + `r8_i_slow`. Gate BLOCK on all three (0-regression rule).
- **Log proof:** eval_golden --db baby_state_stage_eh.db → 99/105 (family); per-letter S/F 100/105 (net flat,
  −1 I_slow +1 U_low), L 99/105. Steal distances: S 16.6, F 17.6, L 16.3/17.4.
- **Layer:** scoring/geometry (NOT a nucleus collision). The stolen clips are the two weakest faint/slow-I
  renditions — baseline margins **r7_i_slow 1.2** (I 16.4 / A 17.6) and **r8_i_slow 1.3** (I 18.1 / A 19.3),
  runner-up **A** in both. Already ~1.2–1.3 from flipping before any /ɛ letter existed.
- **Confidence:** HIGH (baseline margins + per-letter attribution, both measured this session).
- **Why it matters:** the /ɛ family was chosen precisely because its nucleus is ABSENT from the vocab (best
  gate odds). It still blocks — because the blocker is the golden set's pre-existing faint-I fragility (F004),
  not a nucleus overlap. So "pick a distinct nucleus" is necessary but NOT sufficient: fragile golden clips can
  be stolen by any letter that lands nearby. Same wall shape as R (Phase-A: R stole faint i_low/i_quiet).
- **Regression risk of the tempting fixes:**
  - Relax the gate to "net golden count maintained" → would ADOPT S/F (both net flat) but breaks two proven
    clips + sets a precedent of allowing proven-clip trades → violates F007/F014 per-clip discipline + the
    Inviolable Rule (don't weaken a fail-safe). NOT done unilaterally.
  - Recapture / delete templates to dodge the steal → F007/L4: the drain just MOVES (proven repeatedly). Off table.
- **Tradeoff:** strict gate = zero alphabet growth this batch, but zero risk to the 100/105 living memory.
- **Dependency:** unblocking S/F depends on I owning r7/r8_i_slow with margin > ~1.6 — i.e. on strengthening
  I's faint/slow coverage (continual-learning loop), which is itself gate-limited by F014 (frozen clips may be
  uncoverable by live learning). So the lever exists but is not guaranteed.

### Decision options (for the user — governance/vision call, not mine to make unilaterally)
1. **DEFER all three (recommended, gate-honest).** /ɛ family, like R, blocked on pre-fragile faint-I. Confirms
   the clean-adoption ceiling extends to /ɛ under the strict criterion. Living memory stays pristine 100/105.
2. **Strengthen faint-slow-I first, then re-gate S/F.** Run `run_loop --learn`, feed slow/quiet I renditions →
   sleep-consolidate (golden-gated) → re-run the eh per-letter gate. If I then owns r7/r8_i_slow, S/F adopt.
   Honest: may not cover the frozen clips (F014); it's a real attempt, not a promise.
3. **Governance: relax the adoption rule to "net golden non-decrease (100/105 maintained), no T1."** Would
   adopt S/F now (both net flat). This is a deliberate gate change — needs explicit user sign-off; violates the
   current per-clip 0-regression discipline; NOT recommended without proof the trade is safe live.
