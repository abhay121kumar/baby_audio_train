"""Q2 audit: DTW alignment path for Y->I and R->I on the STORED MFCC (Rule 30: features only, no raw audio).
Does DTW collapse the ONSET (/w/ of 'why', /r/ of 'ar') onto I's /ai/? Measure per-frame local cost along the
optimal path, split into query ONSET (first 20% of frames) vs BODY, against the nearest I template vs own.
Read-only; replicates the frozen DTW recurrence (L2 + min-of-3, normalized d/(n+m)) WITH backtracking."""
import pathlib, sys
ROOT = pathlib.Path(r"E:\personal_project_2.o\baby_ai"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"scripts"))
import numpy as np
from eval_golden import load_db
FEAT = 24
DBG = ROOT / "logs" / "debug-20260703-220554" / "all-mfcc"


def dtw_path(a, b):
    n, m = len(a), len(b)
    d = np.full((n+1, m+1), np.inf); d[0, 0] = 0.0
    for i in range(1, n+1):
        for j in range(1, m+1):
            c = float(np.linalg.norm(a[i-1]-b[j-1]))
            d[i, j] = c + min(d[i-1, j], d[i, j-1], d[i-1, j-1])
    # backtrack
    i, j, path = n, m, []
    while i > 0 and j > 0:
        path.append((i-1, j-1))
        step = np.argmin([d[i-1, j-1], d[i-1, j], d[i, j-1]])
        i, j = [(i-1, j-1), (i-1, j), (i, j-1)][step]
    path.reverse()
    return d[n, m]/(n+m), path


def onset_body(query, cand, path, onset_frac=0.2):
    n = len(query)
    cut = max(1, int(onset_frac*n))
    on = [float(np.linalg.norm(query[qi]-cand[ti])) for qi, ti in path if qi < cut]
    bo = [float(np.linalg.norm(query[qi]-cand[ti])) for qi, ti in path if qi >= cut]
    return (np.mean(on) if on else 0.0), (np.mean(bo) if bo else 0.0), cut, n


def nearest(query, templates):
    best, bt, bp = 1e9, None, None
    for tok, blobs in templates.items():
        for b in blobs:
            cand = np.frombuffer(b, "float32").reshape(-1, FEAT)
            dist, path = dtw_path(query, cand)
            if dist < best:
                best, bt, bp, bc = dist, tok, path, cand
    return best, bt, bp, bc


tpl = load_db(str(ROOT/"baby_state_stage.db"))
I = {"i": tpl["i"]}; Y = {"y": tpl["y"]}; R = {"r": tpl["r"]}
for qfile, own in [("y_low.npy", Y), ("r_loud.npy", R)]:
    q = np.load(DBG/qfile).astype("float32")
    di, _, pi, ci = nearest(q, I)
    do, _, po, co = nearest(q, own)
    on_i, bo_i, cut, n = onset_body(q, ci, pi)
    on_o, bo_o, _, _ = onset_body(q, co, po)
    lab = qfile.replace(".npy", "").upper()
    print(f"\n=== {lab}  ({n} frames, onset = first {cut}) ===")
    print(f"  DTW to nearest I : {di:.1f}   onset-avg-cost {on_i:.2f}  body-avg-cost {bo_i:.2f}")
    print(f"  DTW to own {list(own)[0].upper()}    : {do:.1f}   onset-avg-cost {on_o:.2f}  body-avg-cost {bo_o:.2f}")
    print(f"  onset discriminates? own-onset {on_o:.2f} vs I-onset {on_i:.2f}  "
          f"(if ~equal -> onset NOT separating {lab[0]} from I)")

# clipping check (Q1): how many of the 21 benchmark captures saturated near 1.0?
ql = ROOT/"logs"/"debug-20260703-220554"/"all-queries.log"
peaks = [float(l.split("\t")[5]) for l in ql.read_text().splitlines() if "\t" in l and l.split("\t")[5].replace(".","",1).isdigit()]
clip = sum(1 for p in peaks if p >= 0.99)
print(f"\n=== clipping (Q1): {clip}/{len(peaks)} captures at peak>=0.99 (raw-audio saturation risk) ===")
print(f"  peaks>=0.99: driven by gain*clip in _record; peak-norm can't undo saturation harmonic loss.")
