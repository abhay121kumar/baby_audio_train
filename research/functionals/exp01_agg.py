#!/usr/bin/env python
r"""EXP-01 aggregate: R = Dmu/Dmin, argmin-min vs argmin-mean, trained vs untrained. READ-ONLY on the TSV."""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
TSV = ROOT / "research" / "functionals" / "exp01_rows.tsv"
UNTRAINED = {"j", "k", "h"}


def parse(line):
    p = line.rstrip("\n").split("\t")
    cid, truth, role = p[0], p[1], p[2]
    mins, means = {}, {}
    for cell in p[3:]:
        t, mn, mu = cell.split(":")
        mins[t] = float(mn); means[t] = float(mu)
    return cid, truth, role, mins, means


def main():
    rows = [parse(l) for l in TSV.read_text().splitlines() if l.strip()]
    print("EXP-01  R across families (LOO on baby_state_stage_jkh.db)   n=%d\n" % len(rows))

    def block(name, subset):
        n = len(subset)
        if not n:
            return
        cmin = sum(1 for r in subset if argmin(r[3]) == r[1])
        cmean = sum(1 for r in subset if argmin(r[4]) == r[1])
        disagree = sum(1 for r in subset if argmin(r[3]) != argmin(r[4]))
        # among min-WRONG: would mean have been right? (R<0 signature)
        wrong = [r for r in subset if argmin(r[3]) != r[1]]
        mean_saves = sum(1 for r in wrong if argmin(r[4]) == r[1])
        print("[%s] n=%d | DTW-min 1NN acc=%.1f%% | mean 1NN acc=%.1f%% | argmin-min!=argmin-mean: %d (%.0f%%)"
              % (name, n, 100 * cmin / n, 100 * cmean / n, disagree, 100 * disagree / n))
        if wrong:
            print("      min-WRONG=%d ; of those mean-would-be-RIGHT (min/tail-caused)=%d ; both-wrong (overlap)=%d"
                  % (len(wrong), mean_saves, len(wrong) - mean_saves))

    def argmin(d):
        return min(d, key=d.get)

    block("ALL", rows)
    block("TRAINED (a e i o u w y)", [r for r in rows if r[1] not in UNTRAINED])
    block("UNTRAINED (j k h)", [r for r in rows if r[1] in UNTRAINED])
    print()
    # per-query R + disagreements (list the interesting ones)
    print("Disagreements (argmin-min != argmin-mean) — R sign per query:")
    for cid, truth, role, mins, means in rows:
        amin, amean = argmin(mins), argmin(means)
        if amin == amean:
            continue
        own = truth
        rival = min((t for t in mins if t != own), key=lambda t: mins[t])
        dmin = mins[rival] - mins[own]; dmu = means[rival] - means[own]
        R = dmu / dmin if abs(dmin) > 1e-9 else float("nan")
        tag = "min-WRONG" if amin != own else ("min-SAVES" if amean != own else "")
        print("  %-10s(%-6s) own=%s min->%s mean->%s  R=%+.2f  %s"
              % (cid, role, own.upper(), amin.upper(), amean.upper(), R, tag))
    # family confusion (min-wrong): own -> predicted
    print("\nmin-WRONG confusions (own -> heard):")
    conf = {}
    for cid, truth, role, mins, means in rows:
        amin = argmin(mins)
        if amin != truth:
            conf[(truth, amin)] = conf.get((truth, amin), 0) + 1
    for (o, p), n in sorted(conf.items(), key=lambda x: -x[1]):
        print("  %s -> %s : %d" % (o.upper(), p.upper(), n))


if __name__ == "__main__":
    main()
