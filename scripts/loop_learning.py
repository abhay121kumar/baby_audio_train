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
  G5  bounded plasticity: max LEARNED_CAP=2 learned templates per token, role='learned', quality=0.05
      (lowest) -> `upsert_bounded` eviction can only ever displace learned templates, NEVER the enrolled
      style templates. Every kept template gets a provenance line. NOTE (F017): learned-vs-learned
      eviction is NOT forgetting-proof by itself — a new keep can evict a PROVEN old learned template;
      that harm is caught by G6 + the exact commit simulation, added 2026-07-04.
  G6  hardset PER-CLIP 0-regression (F017; tightened 2026-07-04 after loop-191814): the gate blocks any
      candidate whose COMMITTED pool (eviction included, via simulate_commit_pool) makes ANY currently-
      correct hardset clip wrong — same philosophy as golden's 0-regression rule. Count-based "net
      positive" trades are banned (they traded away 3 proven Y clips inside a +7 move). Session-disjoint:
      a session's own failures are promoted into the hardset only AFTER its consolidation.

Pure decision functions are injectable/unit-testable; golden eval reused READ-ONLY from eval_golden.
"""
from __future__ import annotations

import pathlib
import shutil

LEARNED_CAP = 4            # G5: max learned templates per token (stability-plasticity dial).
#                            2 -> 4 (2026-07-04, log-justified: loop-164507 [13]/[15] U candidates with
#                            golden fixed=1 were DISCARDED solely because both U slots held proven
#                            (hardset-load-bearing) coverage -> good learning refused by slot contention.
#                            Raising is SAFE post-F017: every admission is golden+hardset gated and every
#                            eviction is simulated exactly; bound stays finite (7 styles + 4 per token).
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


def _meta_rows(rs) -> list:
    """Normalize meta rows to (template_id, role, blob). Accepts legacy (role, blob) pairs (tid=None)."""
    return [(None, r[0], r[1]) if len(r) == 2 else tuple(r) for r in rs]


def plan_commit(meta: dict, truth: str, blob: bytes, cap: int = LEARNED_CAP,
                loads: dict | None = None) -> tuple:
    """F017 fix (pure): -> (pool_after_commit, victim_template_id). Builds the pool as it will ACTUALLY
    exist after the commit — including the eviction — so the gate judges the exact committed memory.
    `meta` = {token: [(template_id, role, blob), ...] in created order} (legacy (role, blob) accepted).

    EVICTION VICTIM (upgraded 2026-07-04, pre-registered control C3 CONFIRMED): among LEARNED templates,
    evict the LEAST-LOAD-BEARING (fewest hardset wins via `loads`; ties -> oldest). Oldest-first was
    evicting proven coverage (U loads 9/3/0/1 -> it evicted the '9') and froze U learning; least-loaded
    let the U->E fixer pass: keep=True, hardset 48->54, 0 regressions (logs/gate-control2-20260704.log).
    Without `loads`, falls back to oldest-first (legacy). The just-added candidate is never the victim."""
    pool = {t: [row[-1] for row in rs] for t, rs in meta.items()}
    rows = _meta_rows(list(meta.get(truth, ()))) + [(None, "learned", blob)]
    n_styles = sum(1 for _, r, _ in rows if r != "learned")
    victim = None
    if len(rows) > n_styles + cap:
        learned = [(i, tid) for i, (tid, r, _) in enumerate(rows[:-1]) if r == "learned"]
        if loads:
            idx, victim = min(learned, key=lambda it: ((loads or {}).get(it[1], 0), it[0]))
        else:
            idx, victim = learned[0]               # legacy: oldest learned
        del rows[idx]
    pool[truth] = [b for _, _, b in rows]
    return pool, victim


def simulate_commit_pool(meta: dict, truth: str, blob: bytes, cap: int = LEARNED_CAP,
                         loads: dict | None = None) -> dict:
    """Back-compat wrapper: the post-commit pool only (see plan_commit)."""
    return plan_commit(meta, truth, blob, cap, loads)[0]


def learned_loads(hard_dir: pathlib.Path, truth: str, templates: list, matcher, correct_ids: set) -> dict:
    """{learned_template_id: hardset wins}: for each CURRENTLY-CORRECT hardset clip of this truth,
    attribute the winning template among `templates` [(tid, role, blob)]; count wins on learned only.
    This is the load measure behind least-load-bearing eviction (C3)."""
    import csv

    import numpy as np
    wins = {tid: 0 for tid, role, _ in templates if role == "learned"}
    manifest = hard_dir / "manifest.csv"
    if not wins or not manifest.exists():
        return wins
    with open(manifest, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["truth"] != truth or row["clip_id"] not in correct_ids:
                continue
            q = np.load(hard_dir / "clips" / f"{row['clip_id']}.npy").astype("float32").tobytes()
            best_tid, best_d = None, float("inf")
            for tid, role, b in templates:
                d = matcher.distance(q, b)
                if d < best_d:
                    best_d, best_tid = d, tid
            if best_tid in wins:
                wins[best_tid] += 1
    return wins


def gate(blob: bytes, truth: str, enrolled: dict, matcher, evaluate_fn, weighted_fn,
         baseline: dict | None = None, trial_pool: dict | None = None,
         hard_fn=None, hard_before: int | None = None) -> dict:
    """G3+G6 (pure, collaborators injected): gate one candidate.
    Keep iff zero T1 regressions AND weighted score non-decreasing AND (G6, F017) the HARDSET score does
    not decrease. `trial_pool` (from simulate_commit_pool) is the EXACT post-commit memory including
    eviction; without it the legacy addition-only trial is used (unit tests / no-eviction contexts)."""
    before = baseline if baseline is not None else evaluate_fn(enrolled, matcher)
    if trial_pool is not None:
        trial = trial_pool
    else:
        trial = dict(enrolled)
        trial[truth] = list(trial[truth]) + [blob]
    after = evaluate_fn(trial, matcher)
    regressed = [cid for cid in before if before[cid]["correct"] and not after[cid]["correct"]]
    fixed = [cid for cid in before if not before[cid]["correct"] and after[cid]["correct"]]
    t1_regressed = [cid for cid in regressed if before[cid].get("tier") == "T1"]
    wb, _ = weighted_fn(before)
    wa, _ = weighted_fn(after)
    hard_after = hard_fn(trial) if hard_fn is not None else None
    hard_ok = True
    hard_regressed: list = []
    if hard_fn is not None and hard_before is not None:
        if isinstance(hard_after, dict):
            # G6 PER-CLIP (tightened 2026-07-04 after loop-191814 traded away 3 proven Y clips inside a
            # net-positive move): NO clip that was correct may become wrong — same 0-regression
            # philosophy as the golden gate. Count-based net trades are no longer allowed.
            hard_regressed = [cid for cid, ok in hard_before.items()
                              if ok and not hard_after.get(cid, False)]
            hard_ok = not hard_regressed
        else:
            hard_ok = hard_after >= hard_before    # legacy count mode (unit tests / old callers)
    keep = (not t1_regressed) and wa >= wb and hard_ok
    hb_n = sum(hard_before.values()) if isinstance(hard_before, dict) else hard_before
    ha_n = sum(hard_after.values()) if isinstance(hard_after, dict) else hard_after
    return {"keep": keep, "fixed": fixed, "regressed": regressed, "t1_regressed": t1_regressed,
            "weighted_before": wb, "weighted_after": wa,
            "hard_before": hb_n, "hard_after": ha_n, "hard_regressed": hard_regressed,
            "hard_after_detail": hard_after if isinstance(hard_after, dict) else None,
            "after": after, "trial": trial}


def consolidate(candidates: list, enrolled: dict, matcher, evaluate_fn, weighted_fn,
                commit_fn, emit=print, meta_fn=None, hard_fn=None, db_reload_fn=None,
                loads_fn=None) -> list:
    """End-of-session "sleep": gate each candidate sequentially. On KEEP: commit, then RE-READ the pool
    from the DB (ground truth — F017: never carry a simulated pool that may diverge from what commit
    actually wrote). With meta_fn, each candidate is gated on the EXACT post-commit pool (eviction
    included); with hard_fn, the hardset non-decrease guard (G6) is enforced."""
    if not candidates:
        emit(" (no learning candidates this session)")
        return []
    results = []
    emit(f" consolidating {len(candidates)} candidate(s) through the golden gate...")
    baseline = evaluate_fn(enrolled, matcher)
    hard_before = hard_fn(enrolled) if hard_fn is not None else None
    for i, c in enumerate(candidates, 1):
        trial_pool, victim = None, None
        if meta_fn is not None:
            loads = None
            if loads_fn is not None and isinstance(hard_before, dict):
                loads = loads_fn(c["truth"], {cid for cid, ok in hard_before.items() if ok})
            trial_pool, victim = plan_commit(meta_fn(), c["truth"], c["blob"], loads=loads)
        d = gate(c["blob"], c["truth"], enrolled, matcher, evaluate_fn, weighted_fn,
                 baseline=baseline, trial_pool=trial_pool, hard_fn=hard_fn, hard_before=hard_before)
        verdict = "KEPT" if d["keep"] else "DISCARDED"
        hard_note = (f", hardset {d['hard_before']}->{d['hard_after']}"
                     + (f" REGRESSES {len(d['hard_regressed'])} proven clip(s)" if d["hard_regressed"] else "")
                     if d["hard_after"] is not None else "")
        emit(f"  [{i}/{len(candidates)}] {c['truth'].upper()} (turn {c['n']}, {c['reason']}) -> {verdict}"
             f"  (weighted {d['weighted_before']}->{d['weighted_after']}, fixed={len(d['fixed'])},"
             f" regressed={len(d['regressed'])}, T1-regressed={len(d['t1_regressed'])}{hard_note})")
        if d["keep"]:
            if victim is not None:
                commit_fn(c["truth"], c["blob"], victim)   # commit deletes EXACTLY the gated victim (lockstep)
            else:
                commit_fn(c["truth"], c["blob"])
            if db_reload_fn is not None:
                enrolled = db_reload_fn()               # ground truth: what the DB ACTUALLY holds now
                # SPEED (2026-07-04): since plan_commit+lockstep-commit make trial == committed pool BY
                # CONSTRUCTION (tested), the gate's own eval of the trial IS the new baseline — re-running
                # golden+hardset here doubled every keep's cost (~2min/keep at 105+106 clips). Reuse the
                # gate's results when the reloaded pool structurally matches the trial; recompute only on
                # divergence (self-healing).
                same_shape = ({t: len(v) for t, v in enrolled.items()}
                              == {t: len(v) for t, v in d["trial"].items()})
                reuse = same_shape and (hard_fn is None or d.get("hard_after_detail") is not None)
                if reuse:
                    baseline = d["after"]
                    hard_before = d["hard_after_detail"] if hard_fn is not None else None
                else:
                    if not same_shape:
                        emit("  (pool shape diverged from simulation - full re-evaluation, F017 self-heal)")
                    baseline = evaluate_fn(enrolled, matcher)
                    hard_before = hard_fn(enrolled) if hard_fn is not None else None
            else:
                enrolled = d["trial"]
                baseline = d["after"]
                if hard_fn is not None:
                    hard_before = (d["hard_after_detail"] if d.get("hard_after_detail") is not None
                                   else hard_fn(enrolled))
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


def promote_failures(dump_dir: pathlib.Path, hard_dir: pathlib.Path, kept_turns: set,
                     session_tag: str, emit=print) -> list:
    """F018: AUTO-promote this session's mismatch dumps into the hardset at sleep end (the F014 growth
    mechanism, made automatic — manual promotion skipped a session and left the hardset ONE-SIDED, so
    G6 protected one class's territory while the other's losses were invisible).
    Skips: non-letter truths (noise/OOV) and turns whose captures were KEPT this session (they are or
    were templates -> contamination, the n22 rule). Idempotent (existing clip_ids never re-added)."""
    import csv
    import shutil
    manifest = hard_dir / "manifest.csv"
    clips_dir = hard_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    existing = set()
    if manifest.exists():
        with open(manifest, encoding="utf-8") as f:
            existing = {r["clip_id"] for r in csv.DictReader(f)}
    rows = []
    for p in sorted(dump_dir.glob("wrong_*.npy")):
        parts = p.stem.split("_")                     # wrong_<turn>_<truth>_<heard>
        if len(parts) < 4:
            continue
        turn, truth, heard = parts[1], parts[2], parts[3]
        if len(truth) != 1 or not truth.isalpha():    # noise / OOV truth -> never a hardset clip
            continue
        if turn.isdigit() and int(turn) in kept_turns:
            continue                                   # capture became a template -> contamination
        cid = f"h_{truth}_{session_tag}_n{turn}"
        if cid in existing:
            continue
        shutil.copy(p, clips_dir / f"{cid}.npy")
        rows.append((cid, truth, f"loop-{session_tag} turn{turn}", f"heard {heard.upper()} live (auto-promoted)"))
    if rows:
        write_header = not manifest.exists()
        with open(manifest, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(["clip_id", "truth", "source", "note"])
            w.writerows(rows)
    emit(f" hardset grown: +{len(rows)} clips promoted from this session's failures (F014/F018)")
    return [r[0] for r in rows]


def make_commit(conn, acoustic_repo, clock_now_ms) -> callable:
    """Real commit closure (G5): bounded insert into the LEARN db; styles mathematically un-evictable."""
    from core.dto import AcousticTemplateDTO
    from core.enums import FeatureType
    from infrastructure.acoustic import _FEATURE_VERSION

    def commit(token: str, blob: bytes, victim_tid: str | None = None) -> None:
        rows = acoustic_repo.list_for_token(token)
        n_styles = sum(1 for t in rows if t.role != "learned")
        ms = clock_now_ms()
        if victim_tid is not None:
            # lockstep with plan_commit: delete EXACTLY the victim the gate approved evicting (C3 policy)
            conn.execute("DELETE FROM acoustic_memory WHERE template_id=?", (victim_tid,))
        acoustic_repo.upsert_bounded(
            AcousticTemplateDTO(f"{token}:learned-{ms}", token, FeatureType.MFCC, _FEATURE_VERSION,
                                blob, LEARNED_QUALITY, "learned", ms),
            max_n=n_styles + LEARNED_CAP)           # cap backstop stays (no-op when victim already removed)
        conn.commit()
    return commit
