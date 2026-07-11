#!/usr/bin/env python
r"""EXP-01 compute (LOO): per-template MIN & MEAN DTW to every token, leave-one-out on ONE DB.
Isolated (Box C). READ-ONLY frozen matcher + DB. Writes ONLY research/functionals/exp01_rows.tsv (E:).
Usage: exp01_loo.py <db> <tok,tok,...>   (chunk query tokens to stay fast-foreground)
Row: id \t truth \t role \t tok:min:mean \t tok:min:mean ...
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research" / "functionals"))
from infrastructure.acoustic import MfccDtwMatcher  # noqa: E402  (frozen, READ-ONLY)
from _loader import load_templates  # noqa: E402

OUT = ROOT / "research" / "functionals" / "exp01_rows.tsv"
m = MfccDtwMatcher(use_cmn=False)


def main():
    db, qtoks = sys.argv[1], set(sys.argv[2].split(","))
    temps = load_templates(str(ROOT / db))
    tokens = sorted({t["token"] for t in temps})
    lines = []
    for qi, q in enumerate(temps):
        if q["token"] not in qtoks:
            continue
        per = {t: [] for t in tokens}
        for ci, c in enumerate(temps):
            if ci == qi:
                continue  # leave-one-out
            per[c["token"]].append(m.distance(q["feat"], c["feat"]))
        parts = [f"{q['token']}#{qi}", q["token"], q["role"]]
        for t in tokens:
            ds = per[t]
            parts.append("%s:%.2f:%.2f" % (t, min(ds), sum(ds) / len(ds)))
        lines.append("\t".join(parts))
    with open(OUT, "a") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote %d rows  toks=%s" % (len(lines), sys.argv[2]))


if __name__ == "__main__":
    main()
