"""Test the friend's claim: does C0 (energy) dominate/taint the DTW geometry? Read-only, golden + DB."""
import csv
import pathlib
import sys

ROOT = pathlib.Path(r"E:\personal_project_2.o\baby_ai")
sys.path.insert(0, str(ROOT))
import numpy as np
from infrastructure.acoustic import MfccDtwMatcher, _FEAT_DIM
from storage.connection import SqliteDatabase
from storage.repositories import AcousticMemoryRepo

M = MfccDtwMatcher(use_cmn=False)
conn = SqliteDatabase(str(ROOT / "baby_state.db")).connection()
ac = AcousticMemoryRepo(conn)
toks = [r[0] for r in conn.execute("SELECT DISTINCT token_id FROM acoustic_memory")]
T = {t: [(x.role, np.frombuffer(x.vector_blob, "float32").reshape(-1, _FEAT_DIM)) for x in ac.list_for_token(t)] for t in toks}

# (1) per-dim magnitude: does C0 dominate the Euclidean frame cost?
allf = np.concatenate([a for t in T for _, a in T[t]], axis=0)
sd = allf.std(axis=0)
print("PER-DIM STD across all template frames:")
print(f"  C0={sd[0]:.2f}  C1..12 mean={sd[1:13].mean():.2f}  dC0={sd[13]:.2f}  dC1..12 mean={sd[14:].mean():.2f}")
print(f"  C0 / mean(C1..12) ratio = {sd[0]/sd[1:13].mean():.1f}   (>>1 => C0 dominates DTW distance)")

# (2) is O:quiet actually faint? stored peak (quality col)
print("\nSTORED PEAK per template (friend claims quiet templates are noise-washed):")
for t in toks:
    parts = " ".join(f"{r}={q:.3f}" for r, q in conn.execute(
        "SELECT role,quality_score FROM acoustic_memory WHERE token_id=? ORDER BY quality_score", (t,)))
    print(f"  {t.upper()}: {parts}")

# (3) DECISIVE: golden top-1 nearest-token accuracy, FULL 26-dim vs DROP-C0 (remove dims 0 & 13)
GOLD = ROOT / "eval" / "golden_v1"
man = list(csv.DictReader(open(GOLD / "manifest.csv")))


def keep(a, mode):
    return a if mode == "full" else np.delete(a, [0, 13], axis=1)


def acc(mode):
    ok = 0
    for row in man:
        q = keep(np.load(GOLD / "clips" / (row["clip_id"] + ".npy")).astype("float32"), mode)
        bd, best = 1e9, None
        for t in T:
            d = min(M._dtw(q, keep(a, mode)) for _, a in T[t])
            if d < bd:
                bd, best = d, t
        ok += (best == row["truth"])
    return ok, len(man)


for mode in ["full", "dropC0"]:
    o, n = acc(mode)
    print(f"\nGOLDEN top-1 nearest-token ({mode}, no reject): {o}/{n} = {100*o/n:.1f}%")

# (4) boundary min-cross full vs dropC0 (does C0 warp the topology?)
def mc(a, b, mode):
    return min(M._dtw(keep(x, mode), keep(y, mode)) for _, x in T[a] for _, y in T[b])


print()
for pa, pb in [("e", "u"), ("a", "e"), ("o", "u"), ("a", "i")]:
    print(f"min-cross {pa.upper()}-{pb.upper()}: full {mc(pa,pb,'full'):.1f}  dropC0 {mc(pa,pb,'dropC0'):.1f}")
