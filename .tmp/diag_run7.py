"""Decisive diagnostic: is run #7's regression caused by BAD NEW TEMPLATES, or by faint queries/variance?
Read-only (Rule 1 E:, Rule 30 features). Re-scores run #7's 35 dumped queries against the NEW DB and the
OLD backed-up DB, compares leave-one-out separability of both template sets, and dumps A:slow / E:low geometry.
"""
import pathlib
import sys

ROOT = pathlib.Path(r"E:\personal_project_2.o\baby_ai")
sys.path.insert(0, str(ROOT))

import numpy as np
from core.domain.recognition import recognize
from infrastructure.acoustic import MfccDtwMatcher
from storage.connection import SqliteDatabase
from storage.repositories import AcousticMemoryRepo

ALL = ROOT / "logs" / "debug-20260630-003930" / "all-mfcc"      # run #7 queries
NEWDB = str(ROOT / "baby_state.db")
OLDDB = str(ROOT / "baby_state.db.bak-pre2bc-20260630-002009")
m = MfccDtwMatcher(use_cmn=False)


def load(db_path):
    conn = SqliteDatabase(db_path).connection()
    ac = AcousticMemoryRepo(conn)
    toks = [r[0] for r in conn.execute("SELECT DISTINCT token_id FROM acoustic_memory").fetchall()]
    enr = {t: [x.vector_blob for x in ac.list_for_token(t)] for t in toks}
    roles = {t: [(x.role, x.vector_blob) for x in ac.list_for_token(t)] for t in toks}
    return enr, roles


def score_queries(enr):
    npys = sorted(ALL.glob("*.npy"))
    correct = 0
    for npy in npys:
        prompt = npy.stem.split("_")[0]
        q = np.load(npy).astype("float32").tobytes()
        r = recognize(q, enr, m)
        if r.accepted and r.best_token == prompt:
            correct += 1
    return correct, len(npys)


def loo_separability(roles):
    flat = [(t, r, b) for t, rb in roles.items() for (r, b) in rb]
    ok = 0
    for i, (ti, ri, bi) in enumerate(flat):
        best, bl = float("inf"), None
        for j, (tj, rj, bj) in enumerate(flat):
            if i == j:
                continue
            d = m.distance(bi, bj)
            if d < best:
                best, bl = d, tj
        ok += (bl == ti)
    return ok, len(flat)


new_enr, new_roles = load(NEWDB)
old_enr, old_roles = load(OLDDB)

print("=== run #7 queries (35) re-scored vs each template set ===")
cn, n = score_queries(new_enr); print(f"  vs NEW templates (current DB): {cn}/{n}  ({100*cn/n:.1f}%)  [should ~match live 26]")
co, _ = score_queries(old_enr); print(f"  vs OLD templates (pre-2BC backup): {co}/{n}  ({100*co/n:.1f}%)  [seg-mismatch caveat]")

print("\n=== leave-one-out separability of each template DB (template-only, no query) ===")
on, tn = loo_separability(new_roles); print(f"  NEW DB: {on}/{tn} = {100*on/tn:.0f}%")
oo, to = loo_separability(old_roles); print(f"  OLD DB: {oo}/{to} = {100*oo/to:.0f}%")

print("\n=== geometry of suspect NEW templates (nearest other-token vs own-token siblings) ===")
for tok, role in [("a", "slow"), ("e", "low"), ("u", "low")]:
    blob = dict(new_roles[tok])[role]
    dists = []
    for t2, rb in new_roles.items():
        for r2, b2 in rb:
            if t2 == tok and r2 == role:
                continue
            dists.append((f"{t2.upper()}:{r2}", m.distance(blob, b2)))
    dists.sort(key=lambda x: x[1])
    own = [d for n_, d in dists if n_.startswith(tok.upper() + ":")]
    nearest_other = next((n_, d) for n_, d in dists if not n_.startswith(tok.upper() + ":"))
    print(f"  {tok.upper()}:{role}  nearest overall = {dists[0][0]} {dists[0][1]:.1f} | "
          f"nearest non-{tok.upper()} = {nearest_other[0]} {nearest_other[1]:.1f} | "
          f"own-sibling mean = {np.mean(own):.1f} (min {min(own):.1f})")
