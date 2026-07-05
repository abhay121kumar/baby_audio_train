#!/usr/bin/env python
r"""V2-physics EXP-12 — TRAJECTORY GEOMETRY (isolated; CHARTER.md). 2026-07-05.

Advisor's highest-EV idea: every prior rep is STATIC (whole-utterance -> one vector). Speech is a CURVE
gamma(t)=(F1,F2,F3) in formant space. Test the curve's INTRINSIC geometry as identity features:
  - fit a SMOOTH cubic to each formant track (differentiate the SMOOTH model, NOT the noisy estimate --
    this is the correct rebuttal to exp06's noisy finite differences)
  - arc length L (how much articulation moved), mean/max curvature kappa=|v x a|/|v|^3, straightness
    (net displacement / L), energy-weighted arc length.
Questions: (a) is trajectory geometry discriminative at all? (b) does FORMANT-5 + TRAJ-GEOM beat the
static champion 65.3%? (c) does energy-weighted averaging (advisor) help formant-5?
Reads ONLY eval/v2_raw + frozen READ-ONLY. FAST FOREGROUND (E: only)."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research" / "v2_physics"))

import numpy as np  # noqa: E402

from enroll_letters import _analyze  # noqa: E402
from bench import LETTERS, _autocorr, _levinson, rep_formant  # noqa: E402

SR, NFFT, HOP = 16000, 400, 160
SCALE = np.array([500.0, 1500.0, 2500.0])   # normalize F1/F2/F3 to O(1) so geometry is balanced


def formant_track(seg):
    sig = np.asarray(seg, np.float64)
    if sig.size < NFFT:
        sig = np.pad(sig, (0, NFFT - sig.size))
    F, E = [], []
    for i in range(1 + (len(sig) - NFFT) // HOP):
        fr = sig[i * HOP:i * HOP + NFFT]
        E.append(float(np.sqrt(np.mean(fr ** 2))))
        w = fr * np.hamming(NFFT); w = np.append(w[0], w[1:] - 0.97 * w[:-1])
        r = _autocorr(w, 16)
        if r[0] == 0:
            F.append([np.nan, np.nan, np.nan]); continue
        fb = sorted((np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi),
                     -0.5 * (SR / np.pi) * np.log(np.abs(z) + 1e-12))
                    for z in np.roots(_levinson(r, 16)) if np.imag(z) > 0.01)
        fb = [f for f, bw in fb if 90 < f < 4000 and bw < 600]
        F.append([fb[0] if len(fb) > 0 else np.nan,
                  fb[1] if len(fb) > 1 else np.nan,
                  fb[2] if len(fb) > 2 else np.nan])
    return np.array(F), np.array(E)


def _interp_nan(y):
    x = np.arange(len(y)); m = ~np.isnan(y)
    if m.sum() < 2:
        return np.zeros_like(y)
    return np.interp(x, x[m], y[m])


def traj_geom(seg):
    F, E = formant_track(seg)
    n = len(F)
    if n < 4:
        return np.zeros(5)
    t = np.linspace(0, 1, n)
    ts = np.linspace(0, 1, 60)
    curves, vels, accs = [], [], []
    for d in range(3):
        y = _interp_nan(F[:, d]) / SCALE[d]
        deg = min(3, max(1, np.sum(~np.isnan(F[:, d])) - 1))
        p = np.polyfit(t, y, deg)                    # SMOOTH model
        curves.append(np.polyval(p, ts))
        vels.append(np.polyval(np.polyder(p, 1), ts))
        accs.append(np.polyval(np.polyder(p, 2), ts) if deg >= 2 else np.zeros_like(ts))
    G = np.stack(curves, 1); V = np.stack(vels, 1); A = np.stack(accs, 1)   # (60,3)
    speed = np.linalg.norm(V, axis=1) + 1e-9
    dt = ts[1] - ts[0]
    arclen = float(np.sum(speed) * dt)
    cross = np.cross(V, A)
    kappa = np.linalg.norm(cross, axis=1) / (speed ** 3)
    disp = float(np.linalg.norm(G[-1] - G[0]))
    straight = disp / (arclen + 1e-9)
    Ei = _interp_nan(E); Ei = np.interp(ts, t, Ei)
    ew_arclen = float(np.sum(Ei * speed) * dt / (np.sum(Ei) * dt + 1e-9))
    return np.array([arclen, float(np.mean(kappa)), float(np.max(kappa)), straight, ew_arclen])


def formant_ew(seg):
    """FORMANT-5 but energy-WEIGHTED means (advisor: frames not equally important)."""
    F, E = formant_track(seg)
    w = E / (E.sum() + 1e-9)
    def ewm(col):
        m = ~np.isnan(col); return float(np.sum(w[m] * col[m]) / (np.sum(w[m]) + 1e-9)) if m.any() else 0.0
    F2 = F[:, 1]; k = max(1, len(F2) // 3)
    def nm(x): return float(np.nanmean(x)) if np.any(~np.isnan(x)) else 0.0
    o2 = nm(F2[:k])
    return np.array([ewm(F[:, 0]), ewm(F[:, 1]), ewm(F[:, 2]), o2, nm(F2[k:2 * k]) - o2])


REPS = {
    "FORMANT-5 (champion,static)": rep_formant,
    "FORMANT-5-EW (energy-wtd)":   formant_ew,
    "TRAJ-GEOM-5 (curve shape)":   traj_geom,
    "FORMANT-5 + TRAJ-GEOM":       lambda s: np.concatenate([rep_formant(s), traj_geom(s)]),
}


def sessions_full():
    per = {}
    for L in LETTERS:
        for p in (ROOT / "eval" / "v2_raw" / L).glob(f"{L}_*.npy"):
            per.setdefault(p.stem.split("_")[1], set()).add(L)
    return sorted(t for t, ls in per.items() if set(LETTERS) <= ls)


def build(tag, reps):
    d = {r: {L: [] for L in LETTERS} for r in reps}
    for L in LETTERS:
        for p in sorted((ROOT / "eval" / "v2_raw" / L).glob(f"{L}_{tag}_*.npy")):
            seg, pk, du, wy = _analyze(np.load(p))
            if seg is None:
                continue
            s = np.asarray(seg, np.float64)
            for r, fn in reps.items():
                d[r][L].append(fn(s))
    return d


def xacc(tr, te):
    Xtr, ytr, Xte, yte = [], [], [], []
    for L in LETTERS:
        for v in tr[L]:
            Xtr.append(v); ytr.append(L)
        for v in te[L]:
            Xte.append(v); yte.append(L)
    Xtr, Xte = np.vstack(Xtr), np.vstack(Xte)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    perL = {}
    ok = 0
    for q, yl in zip(B, yte):
        pred = ytr[int(np.argmin(np.sqrt(((A - q) ** 2).sum(1))))]
        ok += (pred == yl); perL.setdefault(yl, [0, 0]); perL[yl][1] += 1; perL[yl][0] += (pred == yl)
    return ok / len(yte), perL


def main():
    out = open(ROOT / "logs" / "research-exp12-20260705.log", "w", encoding="utf-8", buffering=1)
    def log(*a): print(*a); print(*a, file=out)
    sess = sessions_full()
    tr, te = build(sess[-2], REPS), build(sess[-1], REPS)
    log(f"EXP-12 TRAJECTORY GEOMETRY  train={sess[-2]} test={sess[-1]}  chance 14.3%\n")
    log(f"  {'representation':30} {'dim':>4} {'x-session':>10}   per-letter")
    for r in REPS:
        acc, perL = xacc(tr[r], te[r])
        dim = len(tr[r][LETTERS[0]][0])
        pl = " ".join(f"{L}:{perL.get(L,[0,0])[0]}/{perL.get(L,[0,0])[1]}" for L in LETTERS)
        log(f"  {r:30} {dim:>4} {acc*100:>9.1f}%   {pl}")
    # Fisher of individual trajectory features (which curve invariant, if any, carries identity)
    both = {L: [traj_geom(np.asarray(_analyze(np.load(p))[0], np.float64))
                for tag in sess for p in sorted((ROOT / "eval" / "v2_raw" / L).glob(f"{L}_{tag}_*.npy"))
                if _analyze(np.load(p))[0] is not None] for L in LETTERS}
    names = ["arc_length", "mean_curv", "max_curv", "straightness", "ew_arclen"]
    log("\n  Fisher ratio of each trajectory feature (between/within, pooled sessions):")
    for d, nm in enumerate(names):
        means = [np.mean([v[d] for v in both[L]]) for L in LETTERS]
        wv = [np.var([v[d] for v in both[L]]) for L in LETTERS]
        log(f"    {np.var(means)/(np.mean(wv)+1e-12):6.2f}  {nm}")
    log("\n  Q: does the DYNAMIC object add identity the STATIC champion lacks? (FORMANT-5+TRAJ vs 65.3%)")
    log("  smoothed-spline curvature != exp06 noisy finite differences. n=1 speaker, 2 sessions. DONE")
    out.close()


if __name__ == "__main__":
    main()
