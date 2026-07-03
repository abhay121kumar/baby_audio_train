# Vowel recognizer — LOCKED v3 (validated). Self-contained record with code + log proof.

> Purpose (user-required 2026-06-30): a DURABLE, standalone record of the validated vowel recognizer so the
> learning survives even if CLAUDE.md or the code is later changed/erased. If everything else is lost, the
> system can be reconstructed from THIS file. Snapshot of the validated DB: `baby_state.db.vowels-v3-LOCKED`.

## STATUS
- **COMMITTED + PERMANENTLY FROZEN (user, 2026-07-02).** The user has committed this recognizer; it is now a
  permanent reference and must NEVER be edited (CLAUDE.md Rule 13). Frozen files/artifacts: `core/domain/recognition.py`,
  `infrastructure/acoustic/__init__.py`, `scripts/enroll_letters.py`, `baby_state.db` (+ `.vowels-v3-LOCKED`),
  `eval/golden_v1/` + `baseline.csv`, feature version 3, reject 25. Future recognition work reuses these READ-ONLY
  in isolated paths; a V2 engine is NEW code, leaving these untouched.
- **LOCKED / VALIDATED for sustained vowels a e i o u.**
- **V1 DECLARED FINAL — TUNING STOPPED (2026-07-01, user decision).** The recognizer is shipped as-is; no further
  scorer/feature/template/threshold tuning. Rationale (evidence-backed, not fatigue): the residual ~4-6% is
  **feature-space overlap on adjacent vowels (A<->E, U<->O), worst on the high-variance SLOW style** — a
  REPRESENTATIONAL ceiling of whole-clip MFCC+DTW, not a bug/threshold/template/normalization fault. Proven by:
  (1) L4 boundary analysis — all stealers are Case-B crowded-region overlaps, none Case-A rogue -> template
  surgery only moves the drain; (2) run #11 deep-trace — DTW is length-normalized (`d[n,m]/(n+m)`, so no
  length bias) and the 2 failures were thin-margin (0.2 / 1.4) slow-style SELF-mismatches, not rogue steals;
  (3) F004 — faint captures do NOT dominate on the locked pipeline (faintest clip 0.0142 was correct).
  **NOT pursued (evidence says won't help): 1b peak/faint gate, Path-B template deletion (F007/L4), scorer
  changes (F005/step-6 keep-min).** **1a continual learning = OPTIONAL research only** (golden-gated; expected
  +1-2% or zero; ungated it would worsen crowded regions — the gate is mandatory if ever tried).
- **To break the ceiling you need a NEW ENGINE, not V1 tuning:** onset/coda weighting, formant-aware features,
  frame attention, an HMM/phoneme-state model, or a small neural acoustic embedding. That is V2 scope (see also
  F011 for the letter-name/consonant boundary).
- Results: golden frozen set **100/105 (95.2%)**; live benchmark **#9 35/35 (100%)**, **#10 33/35 (94.3%)**,
  **#11 33/35 (94.3%)**; post-fix mean **~96%**, floor **94%** (vs the pre-fix 74-89% band — variance collapsed).
- Pipeline: per-style MFCC+DTW, min-scoring. Feature version **3** (24-dim, C0 dropped).

---

## 1. ROOT CAUSE (the breakthrough) — C0 (energy) dominated the DTW distance

MFCC coefficient C0 ≈ frame log-energy. With an unweighted Euclidean DTW frame cost, the coefficient with
the largest spread dominates the distance. Measured over all template frames (current DB):

```
PER-DIM STD across all template frames:
  C0 = 79.58   |  C1..12 mean std = 9.27   |  dC0 = 19.68  |  dC1..12 mean = 2.22
  C0 / mean(C1..12) ratio = 8.6   (>>1 => C0 dominates DTW distance)
```

So the matcher was doing ~loudness-matching, not vowel-matching. Faint clips clustered by ENERGY across
different vowels (e.g. O:quiet peak 0.023, A:slow 0.089 became neighbours), which produced the recurring
"drain" failures (A→U, U→O, E→A) and the high benchmark variance. **Dropping C0 + ΔC0 fixes it.**

### Decisive proof — drop-C0 on the FROZEN golden set (deterministic, no session noise)
```
GOLDEN top-1 nearest-token:
  full 26-dim:  88/105 = 83.8%
  drop-C0 24d: 100/105 = 95.2%      (+12 clips)
  E-clips:     18/21 -> 21/21        (the live "E->A boss" eliminated)
```

---

## 2. THE FIX — exact code (3 files)

### (a) `infrastructure/acoustic/__init__.py` — constants + drop C0/ΔC0 in extract_features
```python
_N_MFCC = 13
_FEAT_DIM = 24                 # MFCC(C1..12) + delta(C1..12). C0 & deltaC0 (energy) DROPPED.
_FEATURE_VERSION = 3           # v3 = C0/deltaC0 dropped (24-dim). v2 templates must be migrated (sliced).

def extract_features(self, utterance):
    import numpy as np
    sig = np.frombuffer(utterance.pcm, dtype=np.int16).astype(np.float32) / 32768.0
    peak = float(np.max(np.abs(sig))) if sig.size else 0.0
    if peak > 0:
        sig = sig / peak                      # amplitude (peak) normalization
    mfcc = self._mfcc(sig)
    feat = np.concatenate([mfcc, self._delta(mfcc)], axis=1)   # MFCC + ΔMFCC (2*_N_MFCC = 26)
    feat = np.delete(feat, [0, _N_MFCC], axis=1)               # drop C0 + ΔC0 (energy) -> 24
    return feat.astype("float32").tobytes()

# CMN is OFF for vowels (gated): in _mfcc(): `if self._use_cmn: mfcc = mfcc - mfcc.mean(axis=0, keepdims=True)`
# All vowel consumers construct MfccDtwMatcher(use_cmn=False). CMN over a 0.4s sustained vowel subtracts the
# vowel's own formants (that is WHY it is off — measured earlier: first-try 83%->94%, margin 2.70->7.00).
```

### (b) `core/domain/recognition.py` — min-scoring (KEEP) + recalibrated reject
```python
DEFAULT_REJECT_DISTANCE = 25.0   # 24-dim/v3 scale: real vowels measured <=22.8, garbage >=27.5 -> 25 in the gap.
DEFAULT_CLOSE_MARGIN   = 1.5

# winner = token with MIN DTW distance over its templates; accept if best <= reject_distance.
# scored.append((token_id, min(matcher.distance(query_features, b) for b in blobs)))
# min-scoring is PROVEN correct for diverse per-style templates (see §5: mean-3 was strictly worse full-set).
```

### (c) `scripts/enroll_letters.py` — segmentation (2B relative threshold + 2C anti-chop). Shared `_analyze`.
```python
REL_K = 0.12                 # speech = >12% of THIS clip's peak (scale-invariant; replaces fixed 0.012)
ABS_FLOOR = 0.006            # ...but never below this (rejects silence/low noise)
GAP_S = 0.30                 # tolerate internal dips up to 300ms (was 0.15 -> chopped slow vowels)
MIN_RETAINED_S = 0.30        # if the trimmed run is shorter, widen to the full voiced span (anti-chop)

def _analyze(audio):
    import numpy as np
    raw_peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    thr = max(ABS_FLOOR, REL_K * raw_peak)                      # 2B: relative, with a silence floor
    mask = np.abs(audio) > thr
    if not mask.any():
        return None, raw_peak, 0.0, [f"silence (peak {raw_peak:.4f} < threshold {thr:.4f})"]
    start = int(np.argmax(mask))
    end, gap, gap_limit, k = start, 0, int(GAP_S * SR), start   # 2C: relaxed gap (300ms)
    while k < len(audio):
        if abs(audio[k]) > thr: end, gap = k, 0
        else:
            gap += 1
            if gap > gap_limit: break
        k += 1
    a = max(0, start - int(0.05 * SR)); b = min(len(audio), end + int(0.05 * SR))
    seg = audio[a:b][: int(MAX_SPEECH_S * SR)]                  # MAX_SPEECH_S = 0.9
    if len(seg) / SR < MIN_RETAINED_S:                          # 2C anti-chop: widen to full voiced span
        idx = np.flatnonzero(mask)
        seg = audio[max(0, int(idx[0]) - int(0.05*SR)) : min(len(audio), int(idx[-1]) + int(0.05*SR))][: int(MAX_SPEECH_S * SR)]
    dur = len(seg) / SR; peak = float(np.max(np.abs(seg)))
    reasons = []
    if dur < MIN_SPEECH_S: reasons.append(...)   # MIN_SPEECH_S = 0.12
    if peak < THRESHOLD:   reasons.append(...)   # THRESHOLD = 0.012 (meter + post-trim peak reject)
    return (None, peak, dur, reasons) if reasons else (seg, peak, dur, [])
```

### (d) Migration (slice stored v2 -> v3, no re-enroll): `.tmp/migrate_dropC0.py`
Slice each stored 26-dim blob with `np.delete(a.reshape(-1,26), [0,13], axis=1)`, set `feature_version=3`, for
BOTH the DB templates AND the golden_v1 clips. Idempotent (skip if already v3 / 24-dim). Rule-30 safe.

---

## 3. LOG PROOF (real numbers captured 2026-06-30)

- **Reject calibration (24-dim distances):** correct-match best-dist p50=13.6, p95=17.2, p99=18.1, **max=22.8**;
  garbage (synthetic silence / white-noise) nearest = **27.5 / 28.2**. Clean gap 23-27.5 -> **reject = 25**.
- **Live benchmark #9 (225733): 35/35 = 100%.** Clean diagonal; **min margin 2.0**; fragile 0/0/0.
- **Live benchmark #10 (231019): 33/35 = 94.3%.** Misses = A→E, U→O (boundary coin-flips, min margin 0.3).
- **Variance collapse:** pre-fix #6/#7/#8 = 88.6 / 74.3 / 88.6 (floor 74, spread ~15pts); post-fix #9/#10 =
  100 / 94.3 (floor 94, spread ~6pts).
- **Old-vs-new templates on the same golden clips (validates it is the FEATURE, not session):** the C0 era
  templates only reached 90/105 even at best; v3 reaches 100/105.

---

## 4. THE VALIDATED RECIPE (one-paragraph reconstruction)
Capture 1.8s window -> `_analyze` (relative-threshold segmentation §2c) -> int16 PCM ->
`MfccDtwMatcher(use_cmn=False).extract_features` (pre-emphasis, mel-fb, DCT to 13 MFCC, +Δ = 26, **drop C0+ΔC0
-> 24**, peak-normalized) -> `recognize()` picks token by **min** DTW over that token's per-style templates,
**accept if best ≤ 25**. Templates = 5 vowels × 7 styles (normal/low/high/quiet/loud/fast/slow). Tests: 230 pass.

---

## 5. WHAT WAS DISPROVEN (do NOT re-try without NEW full-set evidence)
- **min → mean-3 scorer:** full-set re-score = min 31/35 vs mean-3 29/35 (0 recoveries, 2 regressions). KEEP min.
  (mean-3 "looked good" only on a failure-only sample — sample bias, F006.)
- **Template surgery / recapture the "drain":** drains are EMERGENT geometry (moved U:high→A:slow→O:quiet across
  3 runs, none recurring); the stealers are NOT geometric outliers (own siblings nearest). Recapture just moves
  the drain. (F003.)
- **Precision / boundary metric as a gate:** over-flags (O/U flagged worst yet scored 7/7). Geometry alone ≠
  errors; use geometry × influence. (F007.)
- **"Disable CMN":** already off in the vowel pipeline; a no-op. The real E→A fix was drop-C0.

---

## 6. EVAL / OBSERVABILITY INFRA (what makes any future change provable)
- `scripts/eval_golden.py` — frozen 105-clip golden set, tiered (T1 must-never-fail / T2 / T3) + weighted +
  REGRESSION GATE (BLOCK if any T1 regresses or weighted drops). Baseline = 100/105.
- `scripts/analyze_influence.py` — per-clip which template won/stole; `--compare` attributes flips to templates.
- `scripts/analyze_boundary.py` — template-space geometry (Case A bad-template vs Case B crowded-region).
- Failure journal: `doc/failures/` (F001-F008).

---

## 7. ROLLBACK / REPRODUCE
- **Restore validated state:** `copy baby_state.db.vowels-v3-LOCKED baby_state.db`.
- **Verify:** `.venv\Scripts\python.exe scripts\eval_golden.py` (expect 100/105) + `... -m pytest -q` (230).
- **If code lost:** re-apply §2 to a clean MfccDtwMatcher + recognize() + _analyze, set version 3, migrate or
  re-enroll 5 vowels × 7 styles, recalibrate reject from §3, confirm via eval_golden.
- DB backups: `baby_state.db.vowels-v3-LOCKED` (validated v3), `*.bak-preC0-*` (26-dim pre-fix), `*.bak-pre2bc-*`.
