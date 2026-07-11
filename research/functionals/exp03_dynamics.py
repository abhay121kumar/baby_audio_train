#!/usr/bin/env python
r"""EXP-03 (Option: DYNAMICAL). Compare the GENERATING LAW, not the points.
Model each utterance as a linear flow in a shared low-dim space: x_{t+1} ~= A x_t  (Koopman/DMD approximation).
The invariant = spectrum of A (the "law"), NOT the trajectory. Test the user's falsification:
  (S) STABILITY: are the invariants stable across rate (fast/slow) + loudness (quiet/loud)?  [dimensionless vs raw]
  (D) DISCRIMINABILITY: do they separate letters (LOO 1-NN), esp. wall family J/K, vs DTW baseline?
  (X) do they get RIGHT the cases DTW got WRONG (exp01 min-errors)?
  (M) MEANING: what dynamical structure does each letter actually have?
READ-ONLY. Prints + writes research/functionals/exp03_summary.txt (E:).
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "functionals"))
from _loader import load_templates  # noqa: E402

DB = "baby_state_stage_jkh.db"
R = 5           # shared latent dim (Koopman rank)
UNTRAINED = {"j", "k", "h"}
OUT = []


def line(s):
    OUT.append(s); print(s)


def main():
    temps = load_templates(str(ROOT / DB))
    # shared PCA space over ALL frames -> comparable operators across renditions
    allf = np.vstack([t["traj"] for t in temps])
    mu = allf.mean(0)
    _, _, Vt = np.linalg.svd(allf - mu, full_matrices=False)
    comps = Vt[:R]

    def inv(traj):
        Y = (traj - mu) @ comps.T          # T x R  (state in shared space)
        if Y.shape[0] < R + 2:
            return None
        X0, X1 = Y[:-1], Y[1:]
        A = np.linalg.pinv(X0) @ X1         # R x R linear flow operator (the "law")
        lam = np.linalg.eigvals(A).astype(complex)
        mag = np.sort(np.abs(lam))[::-1]
        ang = np.sort(np.abs(np.angle(lam)))
        muc = np.log(lam + 1e-12)           # continuous-time modes
        amu = np.abs(muc) + 1e-9
        zeta = np.sort(-np.real(muc) / amu)             # damping ratios (dimensionless -> rate-invariant)
        fr = np.abs(np.imag(muc)); fr = np.sort(fr / (fr.max() + 1e-9))  # normalized freq shape (rate-invariant)
        return {"raw": np.concatenate([mag, ang]), "dim": np.concatenate([zeta, fr]),
                "mag": mag, "zeta": zeta}

    data = []
    for i, t in enumerate(temps):
        d = inv(t["traj"])
        if d:
            data.append({"id": "%s#%d" % (t["token"], i), "tok": t["token"], "role": t["role"], **d})
    toks = [d["tok"] for d in data]

    def loo(key):
        V = np.stack([d[key] for d in data]); n = len(V); ok = np.zeros(n, bool)
        for i in range(n):
            dist = np.sqrt(((V - V[i]) ** 2).sum(1)); dist[i] = np.inf
            ok[i] = toks[int(dist.argmin())] == toks[i]
        return ok

    okraw, okdim = loo("raw"), loo("dim")
    dtw = {}
    for l in (ROOT / "research" / "functionals" / "exp01_rows.tsv").read_text().splitlines():
        if l.strip():
            p = l.split("\t"); mins = {c.split(":")[0]: float(c.split(":")[1]) for c in p[3:]}
            dtw[p[0]] = min(mins, key=mins.get) == p[1]
    okdtw = np.array([dtw.get(d["id"], False) for d in data])

    line("EXP-03  DYNAMICAL LAW (Koopman/DMD spectrum, R=%d)  LOO 1-NN on %s  n=%d\n" % (R, DB, len(data)))
    line("(D) DISCRIMINABILITY — accuracy:")
    line("            DTW(points)  dyn-raw(law)  dyn-dimensionless(law)")

    def acc(mask, a):
        m = mask; return "%.1f%%(%d/%d)" % (100 * a[m].mean(), a[m].sum(), m.sum()) if m.sum() else "n/a"
    allm = np.ones(len(data), bool)
    tr = np.array([t not in UNTRAINED for t in toks]); un = ~tr
    jk = np.array([t in ("j", "k") for t in toks])
    line("  ALL      %s  %s  %s" % (acc(allm, okdtw), acc(allm, okraw), acc(allm, okdim)))
    line("  TRAINED  %s  %s  %s" % (acc(tr, okdtw), acc(tr, okraw), acc(tr, okdim)))
    line("  UNTR jkh %s  %s  %s" % (acc(un, okdtw), acc(un, okraw), acc(un, okdim)))
    line("  J/K wall %s  %s  %s" % (acc(jk, okdtw), acc(jk, okraw), acc(jk, okdim)))

    line("\n(X) does the LAW get RIGHT what DTW got WRONG?")
    dtw_wrong = ~okdtw
    line("  DTW-wrong=%d ; of those dyn-raw-right=%d ; dyn-dim-right=%d"
         % (dtw_wrong.sum(), (dtw_wrong & okraw).sum(), (dtw_wrong & okdim).sum()))

    line("\n(S) STABILITY across rate (fast vs slow, same letter) vs across-letter — smaller within = more invariant:")
    for key in ("raw", "dim"):
        byrole = {}
        for d in data:
            byrole.setdefault((d["tok"], d["role"]), d[key])
        within, across = [], []
        letters = sorted(set(toks))
        for L in letters:
            f = byrole.get((L, "fast")); s = byrole.get((L, "slow"))
            if f is not None and s is not None:
                within.append(np.linalg.norm(f - s))
        # across: fast of L vs fast of other letters
        fasts = {L: byrole.get((L, "fast")) for L in letters if byrole.get((L, "fast")) is not None}
        for L in fasts:
            for M in fasts:
                if L < M:
                    across.append(np.linalg.norm(fasts[L] - fasts[M]))
        wi = np.mean(within) if within else float("nan")
        ac = np.mean(across) if across else float("nan")
        line("  %-4s within-letter(fast~slow)=%.3f  across-letter(fast vs fast)=%.3f  ratio=%.2f  (%s)"
             % (key, wi, ac, wi / ac if ac else float("nan"),
                "invariant-ish" if ac and wi / ac < 0.7 else "NOT invariant (fast~slow no closer than fast~other)"))

    line("\n(M) MEANING — mean dynamical structure per letter (dominant |lambda|, mean damping zeta):")
    for L in sorted(set(toks)):
        ds = [d for d in data if d["tok"] == L]
        mag1 = np.mean([d["mag"][0] for d in ds])
        z = np.mean([d["zeta"].mean() for d in ds])
        line("  %s: dominant|lambda|=%.3f  mean-damping=%.3f  n=%d" % (L.upper(), mag1, z, len(ds)))

    (ROOT / "research" / "functionals" / "exp03_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
