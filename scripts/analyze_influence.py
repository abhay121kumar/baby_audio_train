"""Template Influence Analyzer -- decision-boundary observability over the golden set (Layer 3).

The golden eval says THAT a clip flipped. This says WHICH template won/stole each decision, deterministically.
NEXA is symbolic memory + min-DTW nearest-neighbour (not a neural net): each template has outsized influence,
so "which template stole this clip" is the core question. Read-only (Rule 1 E:, Rule 30 features-only);
recognition logic untouched (freeze) -- this is tooling.

USAGE:
  python scripts/analyze_influence.py                  # influence map of current DB on golden_v1
  python scripts/analyze_influence.py --db PATH        # influence map of another template set
  python scripts/analyze_influence.py --compare PATH   # attribute every flip (A=current vs B=PATH) to a template
"""
import collections
import csv
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from core.domain.recognition import DEFAULT_REJECT_DISTANCE as REJECT
from infrastructure.acoustic import MfccDtwMatcher
from storage.connection import SqliteDatabase
from storage.repositories import AcousticMemoryRepo

GOLDEN = ROOT / "eval" / "golden_v1"
CLIPS = GOLDEN / "clips"
MANIFEST = GOLDEN / "manifest.csv"
DEFAULT_DB = str(ROOT / "baby_state.db")
M = MfccDtwMatcher(use_cmn=False)


def load_roles(db_path):
    conn = SqliteDatabase(db_path).connection()
    ac = AcousticMemoryRepo(conn)
    toks = [r[0] for r in conn.execute("SELECT DISTINCT token_id FROM acoustic_memory").fetchall()]
    return {t: [(x.role, x.vector_blob) for x in ac.list_for_token(t)] for t in toks}


def golden():
    with open(MANIFEST, encoding="utf-8") as f:
        return [(r["clip_id"], r["truth"]) for r in csv.DictReader(f)]


def rank(qblob, roles):
    """Per token: its min distance + the role that achieved it. Sorted ascending (winner first)."""
    scored = []
    for tok, rb in roles.items():
        d, role = min(((M.distance(qblob, b), r) for r, b in rb), key=lambda x: x[0])
        scored.append((tok, d, role))
    scored.sort(key=lambda x: x[1])
    return scored


def analyze(roles):
    """clip_id -> {truth, win_tok, win_tpl, win_dist, truth_rank, truth_dist, accepted, correct, runner}"""
    out = {}
    for cid, truth in golden():
        q = np.load(CLIPS / f"{cid}.npy").astype("float32").tobytes()
        r = rank(q, roles)
        win_tok, win_dist, win_role = r[0]
        accepted = win_dist <= REJECT
        correct = accepted and win_tok == truth
        truth_rank = next(i for i, (t, _, _) in enumerate(r) if t == truth)
        truth_dist = r[truth_rank][1]
        out[cid] = {"truth": truth, "win_tok": win_tok, "win_tpl": f"{win_tok.upper()}:{win_role}",
                    "win_dist": round(win_dist, 1), "truth_rank": truth_rank, "truth_dist": round(truth_dist, 1),
                    "accepted": accepted, "correct": correct,
                    "runner": f"{r[1][0].upper()} {r[1][1]:.1f}" if len(r) > 1 else "-"}
    return out


def print_map(res, db):
    n = len(res)
    correct = sum(v["correct"] for v in res.values())
    print(f"\nINFLUENCE MAP -- golden_v1 ({n} clips)  vs  {db}")
    print(f"  accuracy = {correct}/{n} = {100*correct/n:.1f}%\n")
    wrong = {c: v for c, v in res.items() if not v["correct"]}
    print(f"  wrong clips ({len(wrong)}) -- truth -> winner via STEALING template (truth's own rank/dist):")
    for c, v in sorted(wrong.items()):
        tag = "REJECT" if not v["accepted"] else f"stole by {v['win_tpl']}"
        print(f"    {c:16} {v['truth'].upper()} -> {v['win_tok'].upper()} ({v['win_dist']})  {tag}"
              f"   [truth {v['truth'].upper()} rank#{v['truth_rank']+1} @ {v['truth_dist']}]")
    # aggregate: which template steals wrong decisions
    steals = collections.Counter(v["win_tpl"] for v in wrong.values() if v["accepted"])
    print("\n  WRONG-WINS BY TEMPLATE (deterministic over golden set):")
    for tpl, k in steals.most_common():
        print(f"    {tpl:12} x{k}")
    # per-template winner exposure (correct vs wrong) + false-rate
    won = collections.Counter(v["win_tpl"] for v in res.values() if v["accepted"])
    won_wrong = collections.Counter(v["win_tpl"] for v in res.values() if v["accepted"] and not v["correct"])
    print("\n  PER-TEMPLATE WINNER EXPOSURE (won = times it won any clip; false-rate among its wins):")
    for tpl, total in won.most_common():
        w = won_wrong.get(tpl, 0)
        if w:
            print(f"    {tpl:12} won {total:2}  (correct {total-w} / wrong {w})  false-rate {100*w/total:.0f}%")


def compare(cur, other_db):
    A = analyze(cur)                       # current (B in user's terms doesn't matter; label clearly)
    B = analyze(load_roles(other_db))
    ca = sum(v["correct"] for v in A.values()); cb = sum(v["correct"] for v in B.values())
    print(f"\nCOMPARE  CURRENT={ca}/{len(A)}   OTHER({other_db})={cb}/{len(B)}\n")
    regr = [c for c in A if c in B and not A[c]["correct"] and B[c]["correct"]]   # current wrong, other right
    fixd = [c for c in A if c in B and A[c]["correct"] and not B[c]["correct"]]   # current right, other wrong
    print(f"  CURRENT-only failures ({len(regr)}) -- what steals them in CURRENT (would be correct under OTHER):")
    for c in sorted(regr):
        print(f"    {c:16} {A[c]['truth'].upper()}: CURRENT -> {A[c]['win_tpl']} ({A[c]['win_dist']})"
              f"   | OTHER -> {B[c]['win_tpl']} ({B[c]['win_dist']})")
    print(f"\n  OTHER-only failures ({len(fixd)}) -- CURRENT gets these right:")
    for c in sorted(fixd):
        print(f"    {c:16} {A[c]['truth'].upper()}: OTHER -> {B[c]['win_tpl']} ({B[c]['win_dist']})"
              f"   | CURRENT -> {A[c]['win_tpl']} ({A[c]['win_dist']})")
    blame = collections.Counter(A[c]["win_tpl"] for c in regr if A[c]["accepted"])
    if blame:
        print("\n  TEMPLATES CAUSING CURRENT-only failures:")
        for tpl, k in blame.most_common():
            print(f"    {tpl:12} x{k}")


def main():
    args = sys.argv[1:]
    db = args[args.index("--db") + 1] if "--db" in args else DEFAULT_DB
    if "--compare" in args:
        compare(load_roles(db), args[args.index("--compare") + 1])
    else:
        print_map(analyze(load_roles(db)), db)


if __name__ == "__main__":
    main()
