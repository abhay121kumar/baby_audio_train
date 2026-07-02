"""Cross-token interference test (the advisor's ask): does adding M/N multi-prototypes (incl. em/en, which
carry the /E/ vowel) STEAL queries from the real vowel golden set? Read-only, offline; NO production write.

Baseline: golden_v1 (105 vowel clips) scored vs the locked vowel templates only  -> should be ~100/105.
Test:     same golden clips scored vs {vowel templates + M/N multi-prototype templates}.
If accuracy drops / vowel clips get classified as M or N, cross-token interference is real.
"""
import csv
import pathlib
import sys

ROOT = pathlib.Path(r"E:\personal_project_2.o\baby_ai")
sys.path.insert(0, str(ROOT))
import numpy as np
from core.domain.recognition import recognize
from infrastructure.acoustic import MfccDtwMatcher, _FEAT_DIM
from storage.connection import SqliteDatabase
from storage.repositories import AcousticMemoryRepo

M = MfccDtwMatcher(use_cmn=False)
conn = SqliteDatabase(str(ROOT / "baby_state.db")).connection()   # read-only
ac = AcousticMemoryRepo(conn)
vtoks = [r[0] for r in conn.execute("SELECT DISTINCT token_id FROM acoustic_memory").fetchall()]
vowels = {t: [x.vector_blob for x in ac.list_for_token(t)] for t in vtoks}   # 24-dim v3 bytes


def load_mn(token, forms):
    d = ROOT / "eval" / f"{token}_labelcollapse_v1"
    blobs = []
    for form in forms:
        for f in sorted(d.glob(f"{form}_*.npy")):
            a = np.delete(np.load(f).astype("float32"), [0, 13], axis=1)   # 26 -> 24 (drop C0/dC0)
            blobs.append(a.tobytes())
    return blobs


mn = {"m": load_mn("m", ["mmm", "em"]), "n": load_mn("n", ["nnn", "en"])}
GOLD = ROOT / "eval" / "golden_v1"
man = list(csv.DictReader(open(GOLD / "manifest.csv")))


def evalpool(pool):
    ok = 0
    stolen = []
    per = {}
    for row in man:
        truth = row["truth"]
        q = np.load(GOLD / "clips" / (row["clip_id"] + ".npy")).astype("float32").tobytes()
        r = recognize(q, pool, M)
        correct = bool(r.accepted and r.best_token == truth)
        ok += correct
        per.setdefault(truth, [0, 0])
        per[truth][0] += correct
        per[truth][1] += 1
        if not correct and r.best_token in ("m", "n"):
            stolen.append((row["clip_id"], truth, r.best_token, round(r.best_distance, 1)))
    return ok, per, stolen


base_ok, base_per, _ = evalpool(vowels)
comb = dict(vowels)
comb.update(mn)
comb_ok, comb_per, stolen = evalpool(comb)

print(f"BASELINE  vowels-only:            {base_ok}/{len(man)}")
print(f"TEST      vowels + M/N multiproto: {comb_ok}/{len(man)}   (delta {comb_ok-base_ok:+d})")
print(f"\nper-vowel accuracy (baseline -> +M/N):")
for t in sorted(base_per):
    print(f"  {t.upper()}: {base_per[t][0]}/{base_per[t][1]} -> {comb_per[t][0]}/{comb_per[t][1]}")
print(f"\nvowel clips STOLEN by M/N (cross-token interference): {len(stolen)}")
for cid, truth, pred, d in stolen:
    print(f"  {cid}: truth {truth.upper()} -> stolen by {pred.upper()} (dist {d})")
