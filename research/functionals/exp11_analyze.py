#!/usr/bin/env python
r"""EXP-11 analyze: does rate-normalization of distances improve classification?
(a) per-QUERY affine correction -> predicted argmin-invariant (sanity: acc unchanged).
(b) per-TEMPLATE-rate bias correction M'[i,j]=M[i,j]-b_rate(j) -> can change argmin. Does it help slow queries
    WITHOUT net regressions? READ-ONLY (assembles saved matrix chunks). Prints + writes exp11_summary.txt (E:).
"""
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
D = ROOT / "research" / "functionals"
OUT = []


def line(s):
    OUT.append(s); print(s)


def main():
    rows = []
    for lo, hi in [(0, 35), (35, 70), (70, 105)]:
        rows.append(np.load(D / ("exp11_rows_%d_%d.npy" % (lo, hi))))
    M = np.vstack(rows)
    n = M.shape[0]
    labs = [l.split("\t") for l in (D / "exp11_labels.tsv").read_text().splitlines()]
    letter = [a for a, _ in labs]
    style = [b for _, b in labs]
    rate = ["fast" if s == "fast" else "slow" if s == "slow" else "normal" for s in style]

    def loo(Mx):
        correct = []
        for i in range(n):
            j = min((j for j in range(n) if j != i), key=lambda j: Mx[i, j])
            correct.append(letter[j] == letter[i])
        return np.array(correct)

    base = loo(M)
    line("EXP-11  rate-normalized distances — does it improve classification?  golden LOO n=%d" % n)
    line("  baseline LOO letter-acc = %.1f%% (%d/%d)" % (100 * base.mean(), base.sum(), n))

    # per-template-rate bias (same-letter pairs), coarse 3-param
    glob = np.mean([M[i, j] for i in range(n) for j in range(n)
                    if i != j and letter[i] == letter[j]])
    b = {}
    for r in ("fast", "normal", "slow"):
        vals = [M[i, j] for i in range(n) for j in range(n)
                if i != j and letter[i] == letter[j] and rate[j] == r]
        b[r] = (np.mean(vals) - glob) if vals else 0.0
    line("  per-template-rate bias b: fast=%+.2f normal=%+.2f slow=%+.2f  (slow>0 = inflated; corr deflates it)"
         % (b["fast"], b["normal"], b["slow"]))

    Mt = M.copy()
    for j in range(n):
        Mt[:, j] -= b[rate[j]]
    corr = loo(Mt)
    fixed = [i for i in range(n) if corr[i] and not base[i]]
    regr = [i for i in range(n) if base[i] and not corr[i]]
    line("\n  (b) per-TEMPLATE-rate correction: acc %.1f%% -> %.1f%%   fixed=%d  regressed=%d"
         % (100 * base.mean(), 100 * corr.mean(), len(fixed), len(regr)))
    for grp, name in [(fixed, "FIXED"), (regr, "REGRESSED")]:
        for i in grp:
            line("      %-8s %s:%s" % (name, letter[i].upper(), style[i]))
    # slow-query breakdown
    slow_idx = [i for i in range(n) if rate[i] == "slow"]
    line("  slow-query acc: baseline %.0f%% -> corrected %.0f%% (n=%d)"
         % (100 * base[slow_idx].mean(), 100 * corr[slow_idx].mean(), len(slow_idx)))

    # (a) per-query affine sanity (subtract row bias) -> argmin invariant
    Mq = M.copy()
    for i in range(n):
        Mq[i, :] -= b[rate[i]]
    aq = loo(Mq)
    line("\n  (a) per-QUERY correction acc = %.1f%% (== baseline, confirms argmin-invariance: %s)"
         % (100 * aq.mean(), "YES" if aq.mean() == base.mean() else "NO"))

    verdict = ("HELPS: net +%d (fixed %d, regr %d)" % (len(fixed) - len(regr), len(fixed), len(regr))) \
        if len(fixed) > len(regr) else \
        ("NO NET GAIN: fixed %d, regr %d -> rate-normalization does NOT improve classification; identity is the "
         "RAW left-tail location (monotone-invariant), confirming the theory's deflationary reading." % (len(fixed), len(regr)))
    line("\n  VERDICT: " + verdict)
    (D / "exp11_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
