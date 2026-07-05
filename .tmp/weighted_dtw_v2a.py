"""V2-A: onset-weighted DTW — the cheap first attack on F015 (discriminative info temporally localized).
Local cost weighted by QUERY frame position: onset (first 20%) x W, body x 1. Tests OFFLINE on stored MFCC:
does onset-weighting flip Y->Y and R->R (vs standard DTW's Y->I, R->I) WITHOUT hurting vowels? Read-only;
frozen recognizer untouched (Rule 11). No mic."""
import pathlib, sys
ROOT = pathlib.Path(r"E:\personal_project_2.o\baby_ai"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"scripts"))
import numpy as np
from eval_golden import load_db
FEAT = 24
DBG = ROOT/"logs"/"debug-20260703-220554"/"all-mfcc"   # Phase-1 R/W/Y benchmark query MFCCs


def wdtw(a, b, w_onset=1.0, onset_frac=0.2):
    n, m = len(a), len(b)
    cut = max(1, int(onset_frac*n))
    wq = np.where(np.arange(n) < cut, w_onset, 1.0)   # weight by QUERY frame position
    d = np.full((n+1, m+1), np.inf); d[0, 0] = 0.0
    for i in range(1, n+1):
        wi = wq[i-1]
        for j in range(1, m+1):
            c = wi * float(np.linalg.norm(a[i-1]-b[j-1]))
            d[i, j] = c + min(d[i-1, j], d[i, j-1], d[i-1, j-1])
    return d[n, m]/(n+m)


def nearest(q, pool, w):
    best, bt = 1e9, None
    for tok, blobs in pool.items():
        for b in blobs:
            dd = wdtw(q, np.frombuffer(b, "float32").reshape(-1, FEAT), w)
            if dd < best:
                best, bt = dd, tok
    return bt, best


stage = load_db(str(ROOT/"baby_state_stage.db"))   # a e i o u w r
live = load_db(str(ROOT/"baby_state_learn.db"))    # strengthened I
pool = dict(stage); pool["i"] = live["i"]          # use strengthened I + R
cases = [("y_low", "y"), ("y_normal", "y"), ("y_high", "y"), ("r_loud", "r"), ("r_slow", "r")]
for W in (1.0, 2.0, 3.0):                          # 1.0 = standard DTW baseline
    print(f"\n--- onset weight = {W}x ---")
    ok = 0
    for qf, truth in cases:
        f = DBG/f"{qf}.npy"
        if not f.exists():
            continue
        q = np.load(f).astype("float32")
        heard, dist = nearest(q, pool, W)
        good = heard == truth
        ok += good
        print(f"  {qf:9} truth {truth.upper()} -> heard {heard.upper()}  ({dist:.1f})  {'OK' if good else 'WRONG'}")
    print(f"  new-letter cases correct: {ok}/{len([1 for qf,_ in cases if (DBG/(qf+'.npy')).exists()])}")

# vowel no-regression spot check: a few golden vowel clips under each weight (does onset-weighting hurt vowels?)
import csv
GOLD = ROOT/"eval"/"golden_v1"
man = [r for r in csv.DictReader(open(GOLD/"manifest.csv"))]
sample = [r for r in man if r["clip_id"] in
          ("r6_a_normal","r6_e_normal","r6_i_normal","r6_o_normal","r6_u_normal","r6_i_low","r6_i_quiet")]
print("\n--- vowel spot-check (onset-weighting must not hurt vowels) ---")
for W in (1.0, 3.0):
    ok = 0
    for r in sample:
        q = np.load(GOLD/"clips"/f"{r['clip_id']}.npy").astype("float32")
        heard, _ = nearest(q, pool, W)
        ok += heard == r["truth"]
    print(f"  weight {W}x: {ok}/{len(sample)} vowel-sample correct")
