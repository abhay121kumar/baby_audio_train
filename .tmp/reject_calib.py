"""Reject-threshold recalibration for the 24-dim (drop-C0) space + does drop-C0 fix E? Read-only."""
import csv
import pathlib
import sys

ROOT = pathlib.Path(r"E:\personal_project_2.o\baby_ai")
sys.path.insert(0, str(ROOT))
import numpy as np
from infrastructure.acoustic import MfccDtwMatcher, _FEAT_DIM
from core.dto import UtteranceDTO
from storage.connection import SqliteDatabase
from storage.repositories import AcousticMemoryRepo

M = MfccDtwMatcher(use_cmn=False)
conn = SqliteDatabase(str(ROOT / "baby_state.db")).connection()
ac = AcousticMemoryRepo(conn)
toks = [r[0] for r in conn.execute("SELECT DISTINCT token_id FROM acoustic_memory")]
raw = {t: [np.frombuffer(x.vector_blob, "float32").reshape(-1, _FEAT_DIM) for x in ac.list_for_token(t)] for t in toks}
GOLD = ROOT / "eval" / "golden_v1"
man = list(csv.DictReader(open(GOLD / "manifest.csv")))


def keep(a, mode):
    return a if mode == "full" else np.delete(a, [0, 13], axis=1)


def best(q, mode):
    sc = sorted(((t, min(M._dtw(q, keep(a, mode)) for a in raw[t])) for t in toks), key=lambda x: x[1])
    return sc[0]


def pct(a, p):
    return float(np.percentile(a, p)) if a else float("nan")


def run(mode):
    corr, wrong, eok, etot = [], [], 0, 0
    for row in man:
        truth = row["truth"]
        q = keep(np.load(GOLD / "clips" / (row["clip_id"] + ".npy")).astype("float32"), mode)
        bt, bd = best(q, mode)
        (corr if bt == truth else wrong).append(bd)
        if truth == "e":
            etot += 1
            eok += (bt == truth)
    return corr, wrong, eok, etot


for mode in ["full", "dropC0"]:
    corr, wrong, eok, etot = run(mode)
    print(f"=== {mode}  top-1 correct={len(corr)}/{len(corr)+len(wrong)}   E={eok}/{etot} ===")
    print(f"  CORRECT best-dist: p50={pct(corr,50):.1f} p90={pct(corr,90):.1f} p95={pct(corr,95):.1f} "
          f"p99={pct(corr,99):.1f} max={max(corr):.1f}")
    if wrong:
        print(f"  WRONG(confusion) best-dist: min={min(wrong):.1f} p25={pct(wrong,25):.1f} p50={pct(wrong,50):.1f}")

# garbage floor in 24-dim: silence + white noise should land FAR (above any real vowel) so reject catches them
rng = np.random.default_rng(0)


def feat24(sig):
    pcm = (np.clip(sig, -1, 1) * 32767).astype("int16").tobytes()
    f = np.frombuffer(M.extract_features(UtteranceDTO("g", pcm, 16000, 0, 400, 400)), "float32").reshape(-1, _FEAT_DIM)
    return keep(f, "dropC0")


print("\nGARBAGE floor (24-dim) -- must be >> real-vowel distances for reject to separate:")
for nm, amp in [("near-silence", 0.006), ("white-noise", 0.3)]:
    g = feat24(amp * rng.standard_normal(int(0.4 * 16000)).astype("float32"))
    bt, bd = best(g, "dropC0")
    print(f"  {nm:13} -> nearest {bt.upper()} dist={bd:.1f}")
