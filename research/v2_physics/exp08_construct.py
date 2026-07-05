#!/usr/bin/env python
r"""V2-physics EXP-08 — CONSTRUCT from measured invariants + validate (isolated; CHARTER.md). 2026-07-05.

Closes the loop: exp07 RANKED physical quantities by identity-invariance. Now BUILD a representation from
the top-ranked ones and test it cross-session against MFCC + the hand-designed formant-5. If the
measurement-derived set matches/beats hand design, the invariant-discovery method is ACTIONABLE.
  invariant-5 = [F2, F2onset_slope, residual, F3, F1]   (top-5 Fisher, drops pitch/energy/generic-motion)
  all-physics  = every exp07 feature (should be WORSE: includes the anti-invariants F0/energy/momentum)
Cross-session 1-NN (Jul-4 train / Jul-5 test). Reads ONLY eval/v2_raw + frozen READ-ONLY. FAST FOREGROUND."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research" / "v2_physics"))

import numpy as np  # noqa: E402

from enroll_letters import _analyze  # noqa: E402
from bench import LETTERS, rep_formant, rep_mfcc  # noqa: E402
from exp07_invariants import FEATS, features, sessions_full  # noqa: E402

INVAR5 = ["F2", "F2onset_slope(targeted)", "residual(excite)", "F3", "F1"]


def vec_from_feats(fd, keys):
    return np.array([fd[k] if not (fd[k] != fd[k]) else 0.0 for k in keys], float)   # nan->0


def build(tag, reps):
    d = {r: {} for r in reps}
    for L in LETTERS:
        for r in reps:
            d[r].setdefault(L, [])
        for p in sorted((ROOT / "eval" / "v2_raw" / L).glob(f"{L}_{tag}_*.npy")):
            seg, pk, du, wy = _analyze(np.load(p))
            if seg is None:
                continue
            fd = features(np.asarray(seg, np.float64))
            for r, fn in reps.items():
                d[r][L].append(fn(seg, fd))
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
    ok = sum(ytr[int(np.argmin(np.sqrt(((A - q) ** 2).sum(1))))] == yl for q, yl in zip(B, yte))
    return ok / len(yte)


def main():
    out = open(ROOT / "logs" / "research-exp08-20260705.log", "w", encoding="utf-8", buffering=1)
    def log(*a): print(*a); print(*a, file=out)
    sess = sessions_full()
    reps = {
        "MFCC-24 (baseline)":       lambda seg, fd: rep_mfcc(seg),
        "FORMANT-5 (hand-design)":  lambda seg, fd: rep_formant(seg),
        "INVARIANT-5 (measured)":   lambda seg, fd: vec_from_feats(fd, INVAR5),
        "ALL-PHYSICS-15":           lambda seg, fd: vec_from_feats(fd, FEATS),
    }
    tr = build(sess[-2], reps); te = build(sess[-1], reps)
    log(f"EXP-08 CONSTRUCT-FROM-INVARIANTS  train={sess[-2]} test={sess[-1]}  (chance 14.3%)\n")
    for r in reps:
        log(f"  {r:28} cross-session = {xacc(tr[r], te[r]) * 100:.1f}%")
    log(f"\n  INVARIANT-5 = {INVAR5}")
    log("  If INVARIANT-5 >= FORMANT-5, the invariant-DISCOVERY method produced a representation as good as")
    log("  hand design. If ALL-PHYSICS-15 < INVARIANT-5, the anti-invariants (pitch/energy/generic-motion)")
    log("  actively HURT -> feature SELECTION by Fisher ratio works. n=1 speaker, 2 sessions. DONE")
    out.close()


if __name__ == "__main__":
    main()
