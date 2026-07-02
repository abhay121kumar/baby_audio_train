"""Layer-4 Boundary Topology -- geometry of the template memory space (read-only; Rule 1 E:, Rule 30 features).

Answers WHY a template steals decisions:
  Case A (bad template): a RIVAL token's template is nearer than the template's OWN siblings (gap <= 0).
                         -> isolated/misplaced; replacing it helps.
  Case B (crowded region): normal geometry (own siblings nearest, gap > 0); the query just degraded into a
                           thin boundary region. -> deleting it only MOVES the drain (the "drain moves" effect).

USE WITH analyze_influence.py (NOT alone): per F007, geometry alone OVER-flags (precision flagged O/U as worst
yet they scored 7/7). The signal is the INTERSECTION: steals clips (influence) AND isolated (here) = Case A.

USAGE: python scripts/analyze_boundary.py [--db PATH]
"""
import itertools
import sys
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from infrastructure.acoustic import MfccDtwMatcher, _FEAT_DIM
from storage.connection import SqliteDatabase
from storage.repositories import AcousticMemoryRepo

M = MfccDtwMatcher(use_cmn=False)


def load(db_path):
    conn = SqliteDatabase(db_path).connection()
    ac = AcousticMemoryRepo(conn)
    toks = [r[0] for r in conn.execute("SELECT DISTINCT token_id FROM acoustic_memory").fetchall()]
    tpls = []
    for t in toks:
        for x in ac.list_for_token(t):
            arr = np.frombuffer(x.vector_blob, dtype="float32").reshape(-1, _FEAT_DIM)
            tpls.append((t, x.role, arr))
    return tpls


def main():
    args = sys.argv[1:]
    db = args[args.index("--db") + 1] if "--db" in args else str(ROOT / "baby_state.db")
    tpls = load(db)
    n = len(tpls)
    D = [[0.0] * n for _ in range(n)]
    for i, j in itertools.combinations(range(n), 2):
        d = M._dtw(tpls[i][2], tpls[j][2])
        D[i][j] = D[j][i] = d
    name = [f"{t.upper()}:{r}" for t, r, _ in tpls]
    tok = [t for t, _, _ in tpls]

    print(f"\nBOUNDARY TOPOLOGY  ({n} templates)  vs  {db}\n")

    # per-template crowding: nearest same-token sibling vs nearest cross-token rival
    rows = []
    for i in range(n):
        same = min((D[i][j] for j in range(n) if j != i and tok[j] == tok[i]), default=float("inf"))
        cross_j = min((j for j in range(n) if tok[j] != tok[i]), key=lambda j: D[i][j])
        cross = D[i][cross_j]
        rows.append((name[i], same, name[cross_j], cross, cross - same))
    print("PER-TEMPLATE crowding (gap = nearest-rival - nearest-own-sibling; gap<=0 ISOLATED, <2 crowded):")
    for nm, same, cnm, cross, gap in sorted(rows, key=lambda r: r[4]):
        flag = "ISOLATED(Case-A?)" if gap <= 0 else ("crowded" if gap < 2 else "safe")
        print(f"  {nm:12} own {same:5.1f}  | rival {cnm:10} {cross:5.1f}  | gap {gap:+5.1f}  {flag}")

    # per token-pair boundary thinness (min closest-approach = decision-relevant under min-scoring)
    toks = sorted(set(tok))
    intra = {}
    for t in toks:
        idx = [i for i in range(n) if tok[i] == t]
        ds = [D[i][j] for i, j in itertools.combinations(idx, 2)]
        intra[t] = sum(ds) / len(ds) if ds else 0.0
    print("\nDANGEROUS BOUNDARIES (token pairs, thinnest first; min-cross = closest two templates):")
    pairs = []
    for a, b in itertools.combinations(toks, 2):
        ia = [i for i in range(n) if tok[i] == a]
        ib = [i for i in range(n) if tok[i] == b]
        crosses = [(D[i][j], name[i], name[j]) for i in ia for j in ib]
        mn = min(crosses, key=lambda x: x[0])
        mean_cross = sum(c[0] for c in crosses) / len(crosses)
        overlap = (intra[a] + intra[b]) / 2 / mean_cross if mean_cross else 0.0
        pairs.append((a.upper(), b.upper(), mn[0], mn[1], mn[2], mean_cross, overlap))
    for a, b, mc, na, nb, meanc, ov in sorted(pairs, key=lambda p: p[2]):
        print(f"  {a}<->{b}  min-cross {mc:5.1f} ({na} ~ {nb})  mean-cross {meanc:5.1f}  overlap {ov:.2f}")

    print("\nPER-TOKEN isolation (intra-spread vs nearest rival token's mean-cross):")
    for t in toks:
        rivals = [(p[5], (p[1] if p[0] == t.upper() else p[0])) for p in pairs if t.upper() in (p[0], p[1])]
        meanc, rival = min(rivals, key=lambda x: x[0])
        print(f"  {t.upper()}  intra-spread {intra[t]:5.1f}  | nearest rival {rival} (mean-cross {meanc:5.1f})"
              + ("  SAFE" if meanc > intra[t] + 3 else "  tight"))


if __name__ == "__main__":
    main()
