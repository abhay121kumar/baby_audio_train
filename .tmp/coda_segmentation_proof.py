"""PROVE (or disprove) the coda-segmentation premise on real data, BEFORE building any scorer. Read-only.
Q1: does argmax(smoothed frame-delta) find a consistent LATE boundary for em/en across varying speeds?
Q2: does coda-only DTW separate em vs en BETTER than whole-clip? (the hard m/n discrimination)
Q3: does coda-cropping push em/en AWAY from vowel-E queries? (the F010 stealing fix)
Control: pure mmm/nnn should have NO clear interior transition (flat delta)."""
import csv
import pathlib
import sys

ROOT = pathlib.Path(r"E:\personal_project_2.o\baby_ai")
sys.path.insert(0, str(ROOT))
import numpy as np
from infrastructure.acoustic import MfccDtwMatcher

M = MfccDtwMatcher(use_cmn=False)
DROP = [0, 13]


def load24(p):
    a = np.load(p).astype("float32")
    return np.delete(a, DROP, axis=1) if a.shape[1] == 26 else a


em = [load24(f) for f in sorted((ROOT / "eval/m_labelcollapse_v1").glob("em_*.npy"))]
en = [load24(f) for f in sorted((ROOT / "eval/n_labelcollapse_v1").glob("en_*.npy"))]
mmm = [load24(f) for f in sorted((ROOT / "eval/m_labelcollapse_v1").glob("mmm_*.npy"))]
nnn = [load24(f) for f in sorted((ROOT / "eval/n_labelcollapse_v1").glob("nnn_*.npy"))]
GOLD = ROOT / "eval/golden_v1"
man = list(csv.DictReader(open(GOLD / "manifest.csv")))
E = [load24(GOLD / "clips" / (r["clip_id"] + ".npy")) for r in man if r["truth"] == "e"]


def sdelta(seq):
    d = np.linalg.norm(np.diff(seq, axis=0), axis=1)
    if len(d) >= 3:
        d = np.convolve(d, np.ones(3) / 3, mode="same")
    return d


def bound(seq, lo=0.15, hi=0.90):
    d = sdelta(seq)
    T = len(seq)
    a, b = max(1, int(lo * T)), max(2, int(hi * T))
    return a + int(np.argmax(d[a:b])), T


print("Q1  BOUNDARY DETECTION (argmax smoothed frame-delta, interior 15-90%):")
for name, grp in [("em", em), ("en", en), ("mmm ctrl", mmm), ("nnn ctrl", nnn)]:
    fr = [bound(s)[0] / bound(s)[1] for s in grp]
    pr = [sdelta(s).max() / (np.median(sdelta(s)) + 1e-9) for s in grp]
    print(f"  {name:9}: boundary-frac mean {np.mean(fr):.2f} std {np.std(fr):.2f}  | peak/median delta {np.mean(pr):.1f}")


def loo(seqs, labels, xform):
    arrs = [xform(s) for s in seqs]
    ok = 0
    for i in range(len(arrs)):
        best, bj = 1e9, -1
        for j in range(len(arrs)):
            if i != j:
                dd = M._dtw(arrs[i], arrs[j])
                if dd < best:
                    best, bj = dd, j
        ok += labels[bj] == labels[i]
    return ok / len(labels)


seqs = em + en
labels = ["em"] * len(em) + ["en"] * len(en)
print(f"\nQ2  em-vs-en LOO discrimination:  whole-clip {loo(seqs, labels, lambda s: s):.2f}"
      f"   coda-only {loo(seqs, labels, lambda s: s[bound(s)[0]:]):.2f}   (chance 0.50)")

coda = lambda s: s[bound(s)[0]:]
E_to_mn_whole = np.mean([min(np.mean([M._dtw(q, t) for t in em]), np.mean([M._dtw(q, t) for t in en])) for q in E])
E_to_mn_coda = np.mean([min(np.mean([M._dtw(coda(q), coda(t)) for t in em]), np.mean([M._dtw(coda(q), coda(t)) for t in en])) for q in E])
E_to_E_whole = np.mean([np.mean([M._dtw(q, t) for t in E if t is not q]) for q in E])
E_to_E_coda = np.mean([np.mean([M._dtw(coda(q), coda(t)) for t in E if t is not q]) for q in E])
print(f"\nQ3  F010 stealing check (mean DTW):")
print(f"   E -> em/en :  whole {E_to_mn_whole:.1f}  coda {E_to_mn_coda:.1f}   (want coda >> whole: coda pushes em/en AWAY from E)")
print(f"   E -> E     :  whole {E_to_E_whole:.1f}  coda {E_to_E_coda:.1f}   (want coda still small: E still matches E)")
