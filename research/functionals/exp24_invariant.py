#!/usr/bin/env python
r"""EXP-24 INVARIANT search (the conservation-law target): is there I(theta) ~constant across nuisance styles
(rate/loudness/pitch) but varying across letters? Per operator: F = between-letter var / within-letter across-style
var (identity/nuisance ratio; high = nuisance-invariant IDENTITY coordinate). Rank operators; build the F-weighted
combination (no fitting -> no overfit) and report its identity/nuisance ratio + letter-separation. READ-ONLY.
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "functionals"))
from exp22_atlas import observe  # noqa: E402

OUT = []


def line(s):
    OUT.append(s); print(s)


def main():
    letters = ("j", "k", "y", "i", "a", "e", "o", "u", "w")
    cols = list(observe(np.zeros(20000)).keys())
    rows, lab = [], []
    for L in letters:
        for base in ("eval/jk_raw", "eval/v2_raw"):
            d = ROOT / base / L
            if d.exists():
                for p in sorted(d.glob("*.npy")):
                    rows.append([observe(np.load(p).astype("float32"))[c] for c in cols]); lab.append(L)
                break
    X = np.array(rows); lab = np.array(lab)
    Xz = (X - X.mean(0)) / (X.std(0) + 1e-9)   # standardize per operator
    L = sorted(set(lab))

    def fratio(col):
        means = [Xz[lab == g, col].mean() for g in L]
        withins = [Xz[lab == g, col].var() for g in L if (lab == g).sum() > 1]
        bvar = np.var(means)
        wvar = np.mean(withins) + 1e-9
        return bvar / wvar

    line("EXP-24  INVARIANT search: identity/nuisance ratio per operator (high = invariant identity coordinate)")
    F = {c: fratio(i) for i, c in enumerate(cols)}
    for c in sorted(cols, key=lambda c: -F[c]):
        tag = "IDENTITY-invariant" if F[c] > 1.0 else ("nuisance-dominated" if F[c] < 0.4 else "mixed")
        line("  %-10s  F(between/within) = %.2f   %s" % (c, F[c], tag))

    # F-weighted combination (weights = normalized F, NO fitting) -> a candidate invariant I(theta)
    w = np.array([max(F[c] - 0.5, 0.0) for c in cols])   # emphasize high-F operators
    if w.sum() > 0:
        w = w / np.linalg.norm(w)
        I = Xz @ w
        means = [I[lab == g].mean() for g in L]
        withins = [I[lab == g].var() for g in L if (lab == g).sum() > 1]
        Fcomb = np.var(means) / (np.mean(withins) + 1e-9)
        line("\n  F-weighted invariant I(theta): identity/nuisance ratio = %.2f (vs best single %.2f)"
             % (Fcomb, max(F.values())))
        line("  -> letter means on I(theta): " + " ".join("%s=%.2f" % (g, means[k]) for k, g in enumerate(L)))
    line("\n  READ: high-F operators are nuisance-invariant identity coordinates; low-F (dur/f0) = nuisances")
    line("  (styles rate/loud/pitch are the within-letter nuisance; between-letter = identity). n=%d, 1 speaker." % len(lab))
    (ROOT / "research" / "functionals" / "exp24_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
