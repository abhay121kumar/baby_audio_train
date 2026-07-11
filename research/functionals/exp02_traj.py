#!/usr/bin/env python
r"""EXP-02 (Option 3): does SPEED-INVARIANT trajectory shape beat DTW-MFCC?
LOO 1-NN on baby_state_stage_jkh.db with 3 metrics:
  (baseline) DTW-MFCC  (read from exp01_rows.tsv: nearest token by min)
  (a) arc-length resample + Euclidean  = shape with SPEED removed (the pre-registered cheap test)
  (b) SRVF resample + Euclidean        = normalized-velocity shape (no DP reparam yet)
READ-ONLY. Writes ONLY research/functionals/exp02_summary.txt (E:) + prints.
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "research" / "functionals"))
from _loader import load_templates  # noqa: E402

DB = "baby_state_stage_jkh.db"
N = 20
UNTRAINED = {"j", "k", "h"}


def arclen(traj):
    d = np.diff(traj, axis=0)
    seg = np.sqrt((d * d).sum(1))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total < 1e-9:
        return np.repeat(traj[:1], N, axis=0).ravel()
    tgt = np.linspace(0, total, N)
    return np.stack([np.interp(tgt, cum, traj[:, i]) for i in range(traj.shape[1])], 1).ravel()


def srvf(traj, eps=1e-6):
    if traj.shape[0] < 2:
        return np.zeros(N * traj.shape[1], dtype=np.float32)
    d = np.diff(traj, axis=0)
    nrm = np.sqrt((d * d).sum(1, keepdims=True))
    q = d / np.sqrt(nrm + eps)
    T = q.shape[0]
    idx = np.linspace(0, T - 1, N)
    return np.stack([np.interp(idx, np.arange(T), q[:, i]) for i in range(q.shape[1])], 1).ravel()


def loo_1nn(vecs, toks):
    V = np.stack(vecs); n = len(toks); correct = np.zeros(n, bool)
    for i in range(n):
        d = np.sqrt(((V - V[i]) ** 2).sum(1)); d[i] = np.inf
        correct[i] = toks[int(d.argmin())] == toks[i]
    return correct


def dtw_from_tsv(ids_order):
    tsv = ROOT / "research" / "functionals" / "exp01_rows.tsv"
    res = {}
    for l in tsv.read_text().splitlines():
        if not l.strip():
            continue
        p = l.split("\t"); cid, truth = p[0], p[1]
        mins = {c.split(":")[0]: float(c.split(":")[1]) for c in p[3:]}
        res[cid] = (truth, min(mins, key=mins.get))
    return res


def main():
    temps = load_templates(str(ROOT / DB))
    toks = [t["token"] for t in temps]
    roles = [t["role"] for t in temps]
    ids = ["%s#%d" % (t["token"], i) for i, t in enumerate(temps)]
    A = loo_1nn([arclen(t["traj"]) for t in temps], toks)
    S = loo_1nn([srvf(t["traj"]) for t in temps], toks)
    dtw = dtw_from_tsv(ids)
    D = np.array([dtw.get(ids[i], (toks[i], None))[1] == toks[i] for i in range(len(toks))])

    out = []

    def line(s):
        out.append(s); print(s)

    def acc(mask, sub):
        return "%.1f%% (%d/%d)" % (100 * sub.mean(), sub.sum(), len(sub)) if len(sub) else "n/a"

    line("EXP-02  trajectory-shape vs DTW  (LOO 1-NN on %s)  n=%d\n" % (DB, len(toks)))
    idx_all = np.arange(len(toks))
    line("           DTW      arc-len   SRVF")
    line("ALL      %8s %8s %8s" % (acc(idx_all, D), acc(idx_all, A), acc(idx_all, S)))
    tr = np.array([t not in UNTRAINED for t in toks])
    line("TRAINED  %8s %8s %8s" % (acc(tr, D[tr]), acc(tr, A[tr]), acc(tr, S[tr])))
    un = ~tr
    line("UNTR jkh %8s %8s %8s" % (acc(un, D[un]), acc(un, A[un]), acc(un, S[un])))
    slow = np.array([r == "slow" for r in roles])
    line("SLOW styl%8s %8s %8s   <- the fast/slow failure family" % (acc(slow, D[slow]), acc(slow, A[slow]), acc(slow, S[slow])))
    fast = np.array([r == "fast" for r in roles])
    line("FAST styl%8s %8s %8s" % (acc(fast, D[fast]), acc(fast, A[fast]), acc(fast, S[fast])))
    # where arc-len fixes what DTW missed and vice-versa
    line("\nDTW-wrong but arc-len-right: " + ", ".join(ids[i] for i in idx_all if not D[i] and A[i]))
    line("arc-len-wrong but DTW-right: " + ", ".join(ids[i] for i in idx_all if D[i] and not A[i]))
    (ROOT / "research" / "functionals" / "exp02_summary.txt").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    main()
