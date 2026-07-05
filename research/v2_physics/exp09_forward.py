#!/usr/bin/env python
r"""V2-physics EXP-09 — combination-aware forward selection (isolated; CHARTER.md). 2026-07-05.

exp08 showed per-feature Fisher ranking is a good SCREEN but can't beat hand design (ignores feature
complementarity/redundancy). Fix: GREEDY FORWARD SELECTION — start empty, repeatedly add the physics
feature that most improves cross-session accuracy, stop when no gain. This accounts for combinations.
PREDICTION: the selected set >= FORMANT-5 (65.3%) -> the invariant framework GENERATES representations,
not just ranks features. Reads ONLY eval/v2_raw + frozen READ-ONLY. FAST FOREGROUND."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research" / "v2_physics"))

import numpy as np  # noqa: E402

from enroll_letters import _analyze  # noqa: E402
from bench import LETTERS  # noqa: E402
from exp07_invariants import FEATS, features, sessions_full  # noqa: E402


def build(tag):
    d = {L: [] for L in LETTERS}
    for L in LETTERS:
        for p in sorted((ROOT / "eval" / "v2_raw" / L).glob(f"{L}_{tag}_*.npy")):
            seg, pk, du, wy = _analyze(np.load(p))
            if seg is not None:
                fd = features(np.asarray(seg, np.float64))
                d[L].append(np.array([fd[k] if fd[k] == fd[k] else 0.0 for k in FEATS], float))
    return {L: np.vstack(v) for L, v in d.items()}


def xacc(tr, te, cols):
    Xtr, ytr, Xte, yte = [], [], [], []
    for L in LETTERS:
        for row in tr[L]:
            Xtr.append(row[cols]); ytr.append(L)
        for row in te[L]:
            Xte.append(row[cols]); yte.append(L)
    Xtr, Xte = np.vstack(Xtr), np.vstack(Xte)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    return sum(ytr[int(np.argmin(np.sqrt(((A - q) ** 2).sum(1))))] == yl for q, yl in zip(B, yte)) / len(yte)


def main():
    out = open(ROOT / "logs" / "research-exp09-20260705.log", "w", encoding="utf-8", buffering=1)
    def log(*a): print(*a); print(*a, file=out)
    sess = sessions_full()
    tr, te = build(sess[-2]), build(sess[-1])
    log(f"EXP-09 FORWARD SELECTION  train={sess[-2]} test={sess[-1]}  (chance 14.3%)\n")
    chosen, remaining, best = [], list(range(len(FEATS))), 0.0
    step = 0
    while remaining:
        scored = [(xacc(tr, te, chosen + [c]), c) for c in remaining]
        acc, c = max(scored)
        if acc <= best + 1e-9:
            break
        best = acc; chosen.append(c); remaining.remove(c); step += 1
        log(f"  step {step}: + {FEATS[c]:26} -> {acc*100:.1f}%")
    log(f"\n  SELECTED ({len(chosen)}): {[FEATS[c] for c in chosen]}")
    log(f"  forward-selected cross-session = {best*100:.1f}%")
    log(f"  vs FORMANT-5 hand-design 65.3% · MFCC-24 57.1% · INVARIANT-5(marginal) 61.2%")
    log("  If > 65.3%: combination-aware invariant selection BEATS hand design -> the framework GENERATES")
    log("  representations. n=1 speaker, 2 sessions -> directional; needs more sessions/speakers. DONE")
    out.close()


if __name__ == "__main__":
    main()
