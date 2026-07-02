"""Where is the consonant failure? Read-only on baby_state.db.consonant-probe-v1 (the enrolled templates).
Tests: (A) can whole-clip DTW separate the twins given CLEAN templates? (B) is the twin-discriminative info
even IN the features (between-class vs within-class, frame-averaged)? (C) which 7-style templates are noisy
(protocol check, esp. voiceless-fricative 'pitch' styles)."""
import pathlib
import sys

ROOT = pathlib.Path(r"E:\personal_project_2.o\baby_ai")
sys.path.insert(0, str(ROOT))
import numpy as np
from infrastructure.acoustic import MfccDtwMatcher
from storage.connection import SqliteDatabase
from storage.repositories import AcousticMemoryRepo

W = 26          # probe stores FULL 26-dim
DROP = [0, 13]
m = MfccDtwMatcher(use_cmn=False)
conn = SqliteDatabase(str(ROOT / "baby_state.db.consonant-probe-v1")).connection()
ac = AcousticMemoryRepo(conn)
toks = [r[0] for r in conn.execute("SELECT DISTINCT token_id FROM acoustic_memory").fetchall()]
T = {t: [(x.role, np.frombuffer(x.vector_blob, "float32").reshape(-1, W)) for x in ac.list_for_token(t)] for t in toks}
flat = [(t, r, a) for t in toks for r, a in T[t]]
print("templates:", {t: len(T[t]) for t in toks})


# ---- A: leave-one-out separability with whole-clip DTW (26 and drop-C0 24) ----
def loo(drop):
    ok = 0
    per = {}
    for i, (ti, ri, ai) in enumerate(flat):
        a = np.delete(ai, DROP, axis=1) if drop else ai
        best, bl = 1e9, None
        for j, (tj, rj, aj) in enumerate(flat):
            if i == j:
                continue
            d = m._dtw(a, np.delete(aj, DROP, axis=1) if drop else aj)
            if d < best:
                best, bl = d, tj
        ok += (bl == ti)
        per.setdefault(ti, [0, 0]); per[ti][0] += (bl == ti); per[ti][1] += 1
    return ok, len(flat), per


print("\n(A) LEAVE-ONE-OUT separability (clean templates, whole-clip DTW) -- can the pipeline separate twins?")
for drop in (False, True):
    ok, n, per = loo(drop)
    tag = "drop-C0 24d" if drop else "full 26d"
    print(f"  {tag}: {ok}/{n} = {100*ok/n:.0f}%   per-letter " + " ".join(f"{t.upper()} {c}/{tt}" for t, (c, tt) in per.items()))


# ---- B: is the twin info IN the features? frame-averaged between-class vs within-class ----
def avgvecs(tok):
    return np.stack([a.mean(axis=0) for _, a in T[tok]])   # (n_templates, 26) frame-averaged spectra


print("\n(B) IS THE TWIN INFO IN THE FEATURES? frame-averaged between-class vs within-class (per coeff)")
for a, b in [("m", "n"), ("s", "f")]:
    A, B = avgvecs(a), avgvecs(b)
    mA, mB = A.mean(0), B.mean(0)
    within = (A.std(0) + B.std(0)) / 2 + 1e-6      # per-coeff within-class spread
    between = np.abs(mA - mB)                       # per-coeff between-class gap
    fisher = between / within                       # >1 => coeff separates the twins beyond their own spread
    sep_coeffs = int((fisher > 1).sum())
    top = np.argsort(-fisher)[:5]
    print(f"  {a.upper()} vs {b.upper()}: coeffs with between>within = {sep_coeffs}/26 ; "
          f"L2 between={np.linalg.norm(mA-mB):.1f}  L2 within={np.linalg.norm(within):.1f}  "
          f"ratio={np.linalg.norm(mA-mB)/np.linalg.norm(within):.2f}")
    print(f"     top separating coeffs (idx:fisher): " + " ".join(f"{int(i)}:{fisher[i]:.1f}" for i in top))


# ---- C: protocol noise -- per-style distance to own-letter centroid (frame-avg space) ----
print("\n(C) PROTOCOL CHECK -- per-style deviation from own-letter centroid (high = noisy/outlier style)")
for tok in toks:
    V = {r: a.mean(axis=0) for r, a in T[tok]}
    cen = np.mean(list(V.values()), axis=0)
    devs = sorted(((float(np.linalg.norm(v - cen)), r) for r, v in V.items()), reverse=True)
    print(f"  {tok.upper()}: " + "  ".join(f"{r}:{d:.1f}" for d, r in devs))
