"""Golden regression eval — deterministic accuracy on a FROZEN labeled clip set (Rule 1 E:, Rule 30 features).

WHY: live benchmarks re-take the user's voice every run, so accuracy moves with session noise (the 80-91%
band). That confound made every change argue-able. The golden set freezes the QUERIES (labeled MFCC clips
consolidated from --dump-all runs) so any change is judged by per-sample fixed/regressed diffs, not a noisy
re-take. This is the missing evaluation infrastructure (the "Gemini superpower" = stable eval, not vibes).

USAGE:
  python scripts/eval_golden.py                 # eval current DB vs golden set; diff against saved baseline
  python scripts/eval_golden.py --set-baseline  # save current result as the baseline
  python scripts/eval_golden.py --db PATH        # eval a different template DB (e.g. the pre-2BC backup)

SCOPE / LIMIT: clips are STORED FEATURES (post-segmentation). This validates SCORER / TEMPLATE / AGGREGATION
changes. It CANNOT test segmentation or front-end gain changes (those precede feature extraction; raw audio
is not stored, Rule 30). For those, use a live benchmark.
"""
import csv
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from core.domain.recognition import recognize
from infrastructure.acoustic import MfccDtwMatcher
from storage.connection import SqliteDatabase
from storage.repositories import AcousticMemoryRepo

GOLDEN = ROOT / "eval" / "golden_v1"
CLIPS = GOLDEN / "clips"
MANIFEST = GOLDEN / "manifest.csv"
BASELINE = GOLDEN / "baseline.csv"
DEFAULT_DB = str(ROOT / "baby_state.db")

# A-PRIORI difficulty tiers BY STYLE (model-INDEPENDENT). Do NOT tier by current correctness/margin — that
# is circular (it protects whatever the model already does). T1 = full-volume normal articulation (must never
# fail) > T2 = pitch/speed variation > T3 = intrinsically faint (low pitch / quiet volume = the F004 zone).
# LIMIT: style is a COARSE proxy — a "normal" clip can still arrive faint (AGC), e.g. r8_u_normal peak 0.020.
# A truer tiering needs per-clip capture peak (a Rule-30-safe scalar) logged at --dump-all time. Future work.
TIER_BY_STYLE = {"normal": "T1", "loud": "T1",
                 "high": "T2", "fast": "T2", "slow": "T2",
                 "low": "T3", "quiet": "T3"}
WEIGHT = {"T1": 5, "T2": 3, "T3": 1}


def tier(style):
    return TIER_BY_STYLE.get(style, "T2")


def weighted(d):
    """(num, den) weighted score over a result/baseline dict (each value has 'style' + bool 'correct')."""
    num = sum(WEIGHT[tier(v["style"])] for v in d.values() if v["correct"])
    den = sum(WEIGHT[tier(v["style"])] for v in d.values())
    return num, den
# source --dump-all runs -> run tag (each contributes 35 labeled clips; truth = filename token)
SOURCES = {"r6": "debug-20260629-235717", "r7": "debug-20260630-003930", "r8": "debug-20260630-010019"}


def build_golden():
    CLIPS.mkdir(parents=True, exist_ok=True)
    rows = []
    for tag, d in SOURCES.items():
        srcdir = ROOT / "logs" / d / "all-mfcc"
        if not srcdir.exists():
            continue
        for npy in sorted(srcdir.glob("*.npy")):
            token, style = npy.stem.split("_", 1)
            cid = f"{tag}_{npy.stem}"
            shutil.copy(npy, CLIPS / f"{cid}.npy")
            rows.append((cid, token, style, tag))
    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "truth", "style", "run"])
        w.writerows(rows)
    return len(rows)


def load_db(db_path):
    conn = SqliteDatabase(db_path).connection()
    ac = AcousticMemoryRepo(conn)
    toks = [r[0] for r in conn.execute("SELECT DISTINCT token_id FROM acoustic_memory").fetchall()]
    return {t: [x.vector_blob for x in ac.list_for_token(t)] for t in toks}


def evaluate(enrolled, matcher):
    res = {}
    with open(MANIFEST, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cid, truth = row["clip_id"], row["truth"]
            q = np.load(CLIPS / f"{cid}.npy").astype("float32").tobytes()
            r = recognize(q, enrolled, matcher)
            res[cid] = {"truth": truth, "pred": r.best_token or "?", "accepted": bool(r.accepted),
                        "correct": bool(r.accepted and r.best_token == truth),
                        "dist": round(r.best_distance, 1), "style": row["style"], "run": row["run"],
                        "tier": tier(row["style"])}
    return res


def save_csv(res, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "truth", "pred", "accepted", "correct", "dist", "style", "run"])
        for cid, v in sorted(res.items()):
            w.writerow([cid, v["truth"], v["pred"], int(v["accepted"]), int(v["correct"]), v["dist"], v["style"], v["run"]])


def load_csv(path):
    res = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            res[row["clip_id"]] = {"correct": row["correct"] == "1", "pred": row["pred"], "style": row["style"]}
    return res


def main():
    args = sys.argv[1:]
    db = DEFAULT_DB
    if "--db" in args:
        db = args[args.index("--db") + 1]
    if not MANIFEST.exists():
        n = build_golden()
        print(f"[built golden_v1: {n} labeled feature-clips from {', '.join(SOURCES)}]")
    matcher = MfccDtwMatcher(use_cmn=False)
    res = evaluate(load_db(db), matcher)
    n = len(res)
    correct = sum(v["correct"] for v in res.values())
    print(f"\nGOLDEN v1 eval  ({db})")
    print(f"  accuracy = {correct}/{n} = {100*correct/n:.1f}%")
    # by run + by style breakdown (which renditions fail, deterministically)
    for key in ("run", "style"):
        agg = {}
        for v in res.values():
            agg.setdefault(v[key], [0, 0])
            agg[v[key]][0] += v["correct"]
            agg[v[key]][1] += 1
        print(f"  by {key}: " + "  ".join(f"{k} {c}/{t}" for k, (c, t) in sorted(agg.items())))
    # tiered + weighted (the slice discipline: not all clips count equally)
    tc, tt = {}, {}
    for v in res.values():
        tc[v["tier"]] = tc.get(v["tier"], 0) + (1 if v["correct"] else 0)
        tt[v["tier"]] = tt.get(v["tier"], 0) + 1
    print("  by TIER: " + "  ".join(f"{t} {tc.get(t,0)}/{tt.get(t,0)}" for t in ("T1", "T2", "T3"))
          + "   (T1=must-never-fail  T2=should-pass  T3=frontier)")
    wn, wd = weighted(res)
    print(f"  WEIGHTED = {wn}/{wd} = {100*wn/wd:.1f}%   (weights T1=5 T2=3 T3=1)")

    if "--set-baseline" in args:
        save_csv(res, BASELINE)
        print(f"\n[baseline saved -> {BASELINE.name}: {correct}/{n}]")
    elif BASELINE.exists():
        base = load_csv(BASELINE)
        fixed = [c for c in res if c in base and res[c]["correct"] and not base[c]["correct"]]
        regr = [c for c in res if c in base and not res[c]["correct"] and base[c]["correct"]]
        t1_regr = [c for c in regr if res[c]["tier"] == "T1"]
        bn, bd = weighted(base)
        print(f"\n  vs baseline: fixed={len(fixed)}  REGRESSED={len(regr)}  (T1 regressions={len(t1_regr)})")
        if regr:
            print("    REGRESSED: " + ", ".join(f"{c}[{res[c]['tier']}]" for c in sorted(regr)))
        if fixed:
            print("    fixed:     " + ", ".join(f"{c}[{res[c]['tier']}]" for c in sorted(fixed)))
        # REGRESSION GATE (4C): reject if any T1 regresses OR weighted score decreases.
        gate = (len(t1_regr) == 0) and (wn / wd >= bn / bd - 1e-9)
        print(f"\n  REGRESSION GATE: {'PASS' if gate else 'BLOCK'}   "
              f"(rule: 0 T1 regressions AND weighted not decreasing)")
        print(f"    T1 regressions = {len(t1_regr)}" + (f" -> {', '.join(sorted(t1_regr))}" if t1_regr else "")
              + f" ; weighted {100*bn/bd:.1f}% -> {100*wn/wd:.1f}%")
    else:
        print("\n  (no baseline yet — run with --set-baseline to freeze this as the reference)")


if __name__ == "__main__":
    main()
