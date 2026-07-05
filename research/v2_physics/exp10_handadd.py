#!/usr/bin/env python
r"""V2-physics EXP-10 — Fisher-GUIDED hand design (isolated; CHARTER.md). 2026-07-05.

Right use of the exp07 diagnostic: not auto-select (exp08/09 lost), but GUIDE hand design. exp07 flagged
residual/excitation (Fisher 1.41, rank 3) as a strong invariant MISSING from the champion formant-5.
Test: formant-5 vs formant-5+residual vs formant-5+F0(pitch, the anti-invariant = negative control).
PREDICTION: +residual >= 65.3% (helps); +pitch < 65.3% (hurts, confirms the diagnostic's sign).
Reads ONLY eval/v2_raw + frozen READ-ONLY. FAST FOREGROUND."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research" / "v2_physics"))

import numpy as np  # noqa: E402

from enroll_letters import _analyze  # noqa: E402
from bench import LETTERS, rep_formant  # noqa: E402
from exp07_invariants import features, sessions_full  # noqa: E402


def _f(fd, k):
    return fd[k] if fd[k] == fd[k] else 0.0


REPS = {
    "FORMANT-5 (champion)":       lambda seg, fd: rep_formant(seg),
    "FORMANT-5 + residual":       lambda seg, fd: np.append(rep_formant(seg), _f(fd, "residual(excite)")),
    "FORMANT-5 + F0 (ctrl,pitch)": lambda seg, fd: np.append(rep_formant(seg), _f(fd, "F0(pitch)")),
    "FORMANT-5 + residual + F3?":  lambda seg, fd: np.append(rep_formant(seg),
                                                             [_f(fd, "residual(excite)"), _f(fd, "centroid")]),
}


def build(tag):
    d = {r: {L: [] for L in LETTERS} for r in REPS}
    for L in LETTERS:
        for p in sorted((ROOT / "eval" / "v2_raw" / L).glob(f"{L}_{tag}_*.npy")):
            seg, pk, du, wy = _analyze(np.load(p))
            if seg is None:
                continue
            s = np.asarray(seg, np.float64); fd = features(s)
            for r, fn in REPS.items():
                d[r][L].append(fn(s, fd))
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
    return sum(ytr[int(np.argmin(np.sqrt(((A - q) ** 2).sum(1))))] == yl for q, yl in zip(B, yte)) / len(yte)


def main():
    out = open(ROOT / "logs" / "research-exp10-20260705.log", "w", encoding="utf-8", buffering=1)
    def log(*a): print(*a); print(*a, file=out)
    sess = sessions_full()
    tr, te = build(sess[-2]), build(sess[-1])
    log(f"EXP-10 FISHER-GUIDED HAND DESIGN  train={sess[-2]} test={sess[-1]}  (chance 14.3%)\n")
    for r in REPS:
        log(f"  {r:30} = {xacc(tr[r], te[r]) * 100:.1f}%")
    log("\n  +residual > 65.3% => the Fisher diagnostic correctly GUIDED an improvement to hand design.")
    log("  +pitch < 65.3% => confirms the diagnostic's sign (pitch is an anti-invariant). n=1 speaker. DONE")
    out.close()


if __name__ == "__main__":
    main()
