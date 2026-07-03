#!/usr/bin/env python
r"""Loop v1 — golden-gated continual learning (end-of-session consolidation). ISOLATED module.

The digital-child mechanism: verified corrections from the autonomous loop become CANDIDATE templates;
at session end ("sleep") each candidate must pass the GOLDEN GATE before being remembered.

GUARDS (all binding; from F010/F012/F013 + big-model training lessons):
  G1  separate seeded DB (`baby_state_learn.db` copied once from the FROZEN `baby_state.db`, Rule 13).
      Rollback = delete the copy. The frozen DB/recognizer are never written.
  G2  vocab guard (F013): truth must be an ENROLLED token — OOV corrections are logged, never learned.
  G3  golden gate (replay eval): keep a candidate ONLY if zero T1 regressions AND weighted score
      non-decreasing on the frozen 105-clip golden set. Catches label typos + cross-token stealing.
  G4  boundary-only learning: learn from MISMATCH only when UNCERTAIN, margin < 3.0, or REJECT-with-
      features (the F004 faint-rendition lever). High-margin CONFIDENT-wrongs (n23 class) are SKIPPED —
      min-DTW is monotone-expansive, and a deep-in-rival-territory template = self-inflicted F010.
  G5  bounded plasticity + forgetting-proof eviction: max LEARNED_CAP=2 learned templates per token,
      role='learned', quality=0.05 (lowest) -> `upsert_bounded` eviction can only ever displace learned
      templates, NEVER the enrolled style templates. Every kept template gets a provenance line.

Pure decision functions are injectable/unit-testable; golden eval reused READ-ONLY from eval_golden.
"""
from __future__ import annotations

import pathlib
import shutil

LEARNED_CAP = 2            # G5: max learned templates per token (stability-plasticity dial)
LEARNED_QUALITY = 0.05     # G5: below every enrolled style's quality -> styles are never eviction victims
MARGIN_LEARN_MAX = 3.0     # G4: only boundary-confusion mismatches are learnable


def ensure_learn_db(root: pathlib.Path) -> str:
    """G1: seed `baby_state_learn.db` from the FROZEN baby_state.db (copy once; never write the original)."""
    src = root / "baby_state.db"
    dst = root / "baby_state_learn.db"
    if not dst.exists():
        shutil.copyfile(src, dst)
    return str(dst)


def eligible(state: str, margin: float, truth: str, enrolled: dict, has_features: bool) -> tuple[bool, str]:
    """G2+G4 (pure): may this verified-MISMATCH turn become a learning candidate?"""
    if truth not in enrolled:
        return False, "OOV truth (F013 guard) - logged only"
    if not has_features:
        return False, "no features (capture rejected before extraction)"
    if state == "REJECT":
        return True, "reject-with-features (faint/new rendition - F004 lever)"
    if state == "UNCERTAIN":
        return True, "uncertain mismatch (boundary confusion)"
    if 0.0 <= margin < MARGIN_LEARN_MAX:
        return True, f"confident but thin margin ({margin:.1f} < {MARGIN_LEARN_MAX})"
    return False, f"confident-wrong with high margin ({margin:.1f}) - suspicious, skipped (n23 class)"


def gate(blob: bytes, truth: str, enrolled: dict, matcher, evaluate_fn, weighted_fn,
         baseline: dict | None = None) -> dict:
    """G3 (pure, collaborators injected): golden-gate one candidate.
    Keep iff zero T1 regressions AND weighted score non-decreasing vs the baseline (no-candidate) eval."""
    before = baseline if baseline is not None else evaluate_fn(enrolled, matcher)
    trial = dict(enrolled)
    trial[truth] = list(trial[truth]) + [blob]
    after = evaluate_fn(trial, matcher)
    regressed = [cid for cid in before if before[cid]["correct"] and not after[cid]["correct"]]
    fixed = [cid for cid in before if not before[cid]["correct"] and after[cid]["correct"]]
    t1_regressed = [cid for cid in regressed if before[cid].get("tier") == "T1"]
    wb, _ = weighted_fn(before)
    wa, _ = weighted_fn(after)
    keep = not t1_regressed and wa >= wb
    return {"keep": keep, "fixed": fixed, "regressed": regressed, "t1_regressed": t1_regressed,
            "weighted_before": wb, "weighted_after": wa,
            "after": after, "trial": trial}


def consolidate(candidates: list, enrolled: dict, matcher, evaluate_fn, weighted_fn,
                commit_fn, emit=print) -> list:
    """End-of-session "sleep": gate each candidate sequentially. On KEEP: commit + carry the improved
    template set forward (so later candidates are judged against the already-updated memory)."""
    if not candidates:
        emit(" (no learning candidates this session)")
        return []
    results = []
    emit(f" consolidating {len(candidates)} candidate(s) through the golden gate...")
    baseline = evaluate_fn(enrolled, matcher)
    for i, c in enumerate(candidates, 1):
        d = gate(c["blob"], c["truth"], enrolled, matcher, evaluate_fn, weighted_fn, baseline=baseline)
        verdict = "KEPT" if d["keep"] else "DISCARDED"
        emit(f"  [{i}/{len(candidates)}] {c['truth'].upper()} (turn {c['n']}, {c['reason']}) -> {verdict}"
             f"  (weighted {d['weighted_before']}->{d['weighted_after']}, fixed={len(d['fixed'])},"
             f" regressed={len(d['regressed'])}, T1-regressed={len(d['t1_regressed'])})")
        if d["keep"]:
            commit_fn(c["truth"], c["blob"])
            enrolled = d["trial"]           # carry improved memory forward for the next candidate
            baseline = d["after"]
        results.append({**c, "keep": d["keep"], "fixed": len(d["fixed"]), "regressed": len(d["regressed"])})
    kept = sum(1 for r in results if r["keep"])
    emit(f" learning done: {kept} kept, {len(results) - kept} discarded.")
    return results


def score_hardset(hard_dir: pathlib.Path, enrolled: dict, matcher, recognize_fn=None) -> dict:
    """F014 usefulness measure (REPORT-ONLY, not a gate): score the frozen live-failure hardset
    (eval/hard_v1: features-only clips promoted from loop wrong-captures) against a template set."""
    import csv

    import numpy as np
    if recognize_fn is None:
        from core.domain.recognition import recognize as recognize_fn
    manifest = hard_dir / "manifest.csv"
    if not manifest.exists():
        return {"n": 0, "correct": 0, "details": []}
    details = []
    with open(manifest, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            blob = np.load(hard_dir / "clips" / f"{row['clip_id']}.npy").astype("float32").tobytes()
            r = recognize_fn(blob, enrolled, matcher)
            ok = bool(r.accepted and r.best_token == row["truth"])
            details.append((row["clip_id"], row["truth"], (r.best_token or "?"), ok))
    return {"n": len(details), "correct": sum(1 for d in details if d[3]), "details": details}


def make_commit(conn, acoustic_repo, clock_now_ms) -> callable:
    """Real commit closure (G5): bounded insert into the LEARN db; styles mathematically un-evictable."""
    from core.dto import AcousticTemplateDTO
    from core.enums import FeatureType
    from infrastructure.acoustic import _FEATURE_VERSION

    def commit(token: str, blob: bytes) -> None:
        rows = acoustic_repo.list_for_token(token)
        n_styles = sum(1 for t in rows if t.role != "learned")
        ms = clock_now_ms()
        acoustic_repo.upsert_bounded(
            AcousticTemplateDTO(f"{token}:learned-{ms}", token, FeatureType.MFCC, _FEATURE_VERSION,
                                blob, LEARNED_QUALITY, "learned", ms),
            max_n=n_styles + LEARNED_CAP)
        conn.commit()
    return commit
