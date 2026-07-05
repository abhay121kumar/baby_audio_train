#!/usr/bin/env python
r"""V2-physics EXP-05 — CROSS-SESSION identity preservation (isolated; CHARTER.md). 2026-07-05.

The field-grade test the whole track was gated on: does the geometry SURVIVE TIME? Train on one real
session, classify the OTHER real session (leakage-free — different day/renditions, no synthetic proxy).
Answers the advisor's harder question directly (real speaking-rate variation, not interpolation).

Metrics (advisor):
  - IDENTITY PRESERVATION = cross-session 1-NN letter accuracy (does a letter's vector stay in its own
    class across sessions?). This is what actually matters — movement is fine IF it stays in-class.
  - per-letter cross-session accuracy (which letters keep identity across time, which drift out).
Auto-discovers the 2 most recent sessions with full 7-letter coverage. Reads ONLY eval/v2_raw + frozen
primitives READ-ONLY. FAST FOREGROUND (no Monitor/bg/C:)."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research" / "v2_physics"))

import numpy as np  # noqa: E402

from enroll_letters import _analyze  # noqa: E402
from bench import LETTERS, rep_formant, rep_lpc, rep_mfcc  # noqa: E402 -- reuse reps (isolated)

REPS = {"MFCC-24": rep_mfcc, "FORMANT-5": rep_formant, "LPC-8": rep_lpc}


def sessions_with_full_coverage():
    per = {}
    for L in LETTERS:
        for p in (ROOT / "eval" / "v2_raw" / L).glob(f"{L}_*.npy"):
            tag = p.stem.split("_")[1]
            per.setdefault(tag, set()).add(L)
    full = sorted(t for t, ls in per.items() if set(LETTERS) <= ls)
    return full


def load_session(tag):
    d = {}
    for L in LETTERS:
        cs = []
        for p in sorted((ROOT / "eval" / "v2_raw" / L).glob(f"{L}_{tag}_*.npy")):
            seg, pk, du, wy = _analyze(np.load(p))
            if seg is not None:
                cs.append(np.asarray(seg, np.float64))
        d[L] = cs
    return d


def feats(data, fn):
    X, y = [], []
    for L, cs in data.items():
        for s in cs:
            X.append(fn(s)); y.append(L)
    return np.vstack(X).astype(np.float64), y


def xsession_1nn(Xtr, ytr, Xte, yte, k=None):
    mu = Xtr.mean(0); A = Xtr - mu; B = Xte - mu
    if k is not None and k < A.shape[1]:
        _, _, Vt = np.linalg.svd(A, full_matrices=False)
        A = A @ Vt[:k].T; B = B @ Vt[:k].T
    sd = A.std(0) + 1e-9
    A, B = A / sd, B / sd
    perL = {}
    ok = 0
    for q, ql in zip(B, yte):
        pred = ytr[int(np.argmin(np.sqrt(((A - q) ** 2).sum(1))))]
        ok += (pred == ql)
        perL.setdefault(ql, [0, 0]); perL[ql][1] += 1; perL[ql][0] += (pred == ql)
    return ok / len(yte), perL


def main():
    out = open(ROOT / "logs" / "research-exp05-20260705.log", "w", encoding="utf-8", buffering=1)
    def log(*a): print(*a); print(*a, file=out)
    full = sessions_with_full_coverage()
    log(f"sessions with full 7-letter coverage: {full}")
    if len(full) < 2:
        log("NEED >=2 full sessions for cross-session. Only have: " + str(full) + "  DONE"); out.close(); return
    s_tr, s_te = full[-2], full[-1]                      # two most recent
    log(f"train = {s_tr}   test = {s_te}   (leakage-free: different days/renditions)\n")
    tr, te = load_session(s_tr), load_session(s_te)
    log(f"  {'representation':16} {'X-session acc':>14} {'@5d':>7}   per-letter (test-session)")
    for name, fn in REPS.items():
        Xtr, ytr = feats(tr, fn); Xte, yte = feats(te, fn)
        acc, perL = xsession_1nn(Xtr, ytr, Xte, yte)
        acc5, _ = xsession_1nn(Xtr, ytr, Xte, yte, k=5)
        pl = " ".join(f"{L}:{perL.get(L,[0,0])[0]}/{perL.get(L,[0,0])[1]}" for L in LETTERS)
        log(f"  {name:16} {acc*100:>13.1f}% {acc5*100:>6.1f}%   {pl}")
    log("\nIDENTITY PRESERVATION across time (chance 14.3%). This is the field-grade test — the geometry")
    log("either survives a different day or it does not. Also run both directions if needed. DONE")
    out.close()


if __name__ == "__main__":
    main()
