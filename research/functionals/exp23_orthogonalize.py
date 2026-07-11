#!/usr/bin/env python
r"""EXP-23 ORTHOGONALIZE the operator space -> the TRUE independent-coordinate count of speech identity.
The atlas's 12 operators are spectral-correlated (overstates dimensionality). PCA the standardized operator
matrix over ALL utterances: (1) effective dimensionality (participation ratio + PCs for 90% var), (2) name each
independent axis by its operator loadings, (3) rebuild the atlas in ORTHOGONAL coordinates (family x PC AUC) ->
which INDEPENDENT coordinate separates which family. READ-ONLY. Prints + writes exp23_summary.txt.
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research" / "functionals"))
from exp22_atlas import observe  # noqa: E402  (reuse the operator panel)

OUT = []


def line(s):
    OUT.append(s); print(s)


def load(letter):
    for base in ("eval/jk_raw", "eval/v2_raw"):
        d = ROOT / base / letter
        if d.exists():
            return [observe(np.load(p).astype("float32")) for p in sorted(d.glob("*.npy"))]
    return []


def auc(a, b):
    return float(np.mean([1.0 if x > y else 0.0 for x in a for y in b])) if len(a) and len(b) else 0.5


def main():
    letters = ("j", "k", "y", "i", "a", "e", "o", "u", "w")
    data = {L: load(L) for L in letters}
    cols = list(observe(np.zeros(20000)).keys())
    rows, labels = [], []
    for L in letters:
        for o in data[L]:
            rows.append([o[c] for c in cols]); labels.append(L)
    X = np.array(rows); labels = np.array(labels)
    line("EXP-23  operator orthogonalization  (n=%d utterances, %d operators)" % (X.shape[0], X.shape[1]))
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xz = (X - mu) / sd
    C = np.cov(Xz.T)
    w, V = np.linalg.eigh(C)
    idx = np.argsort(w)[::-1]; w = w[idx]; V = V[:, idx]
    w = np.clip(w, 0, None)
    var = w / w.sum()
    cum = np.cumsum(var)
    PR = (w.sum() ** 2) / (np.sum(w ** 2) + 1e-12)
    n90 = int(np.searchsorted(cum, 0.90) + 1)
    line("\n  eigenvalue variance %%: " + " ".join("%.0f" % (100 * v) for v in var))
    line("  cumulative %%:          " + " ".join("%.0f" % (100 * c) for c in cum))
    line("  EFFECTIVE DIMENSIONALITY: participation ratio = %.1f ; PCs for 90%% var = %d (of %d operators)"
         % (PR, n90, X.shape[1]))

    line("\n  independent-axis interpretation (top operator loadings):")
    for k in range(min(5, V.shape[1])):
        load_k = sorted(zip(cols, V[:, k]), key=lambda t: -abs(t[1]))[:3]
        line("    PC%d (%.0f%% var): %s" % (k + 1, 100 * var[k],
             ", ".join("%s%+.2f" % (c, wv) for c, wv in load_k)))

    scores = Xz @ V
    line("\n  ORTHOGONAL ATLAS — |AUC-0.5| of each family on each independent PC:")
    fams = [("j", "k", "cons"), ("y", "i", "glide"), ("w", "u", "glide"),
            ("a", "e", "vow"), ("u", "o", "vow"), ("a", "u", "vow")]
    npc = min(6, scores.shape[1])
    line("    family(type)   " + " ".join("PC%-4d" % (k + 1) for k in range(npc)))
    for a, b, t in fams:
        ia = np.where(labels == a)[0]; ib = np.where(labels == b)[0]
        sens = [abs(auc(scores[ia, k], scores[ib, k]) - 0.5) for k in range(npc)]
        line("    %s/%s(%-5s  " % (a.upper(), b.upper(), t) + " ".join("%.2f " % s for s in sens)
             + "  -> top PC%d" % (int(np.argmax(sens)) + 1))
    (ROOT / "research" / "functionals" / "exp23_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
