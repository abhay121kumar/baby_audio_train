#!/usr/bin/env python
r"""EXP-08a GENERATOR-LAW probe: does theta (speaking style = a physical parameter) lawfully control F(d)'s left
tail? For each golden clip, measure its distance to the nearest same-letter rendition (the left-tail quantity
recognition uses). Aggregate by STYLE across letters; rank; test cross-letter CONSISTENCY. If the reduced/extreme
styles (slow/quiet) are systematically the farthest-out EVERYWHERE, theta lawfully deforms F -> first handle on
F(d|theta). READ-ONLY frozen matcher + golden clips. Prints + writes exp08a_summary.txt (E:).
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from infrastructure.acoustic import MfccDtwMatcher  # noqa: E402

m = MfccDtwMatcher(use_cmn=False)
OUT = []
STYLES = ["normal", "low", "high", "quiet", "loud", "fast", "slow"]


def line(s):
    OUT.append(s); print(s)


def main():
    cdir = ROOT / "eval" / "golden_v1" / "clips"
    clips = []
    for p in sorted(cdir.glob("*.npy")):
        parts = p.stem.split("_")  # r7_i_slow -> [r7, i, slow]
        if len(parts) < 3:
            continue
        letter, style = parts[1], parts[2]
        clips.append({"letter": letter, "style": style,
                      "feat": np.ascontiguousarray(np.load(p).astype("float32")).tobytes()})
    letters = sorted({c["letter"] for c in clips})
    # nearest same-letter distance per clip
    for i, c in enumerate(clips):
        ds = [m.distance(c["feat"], o["feat"]) for j, o in enumerate(clips)
              if j != i and o["letter"] == c["letter"]]
        c["nearest"] = min(ds) if ds else float("nan")

    # aggregate by style
    line("EXP-08a  generator-law probe: nearest same-letter distance (F left tail) by STYLE")
    by_style = {s: [c["nearest"] for c in clips if c["style"] == s] for s in STYLES}
    line("\n  style     mean-nearest   (n)")
    for s in sorted(STYLES, key=lambda s: np.mean(by_style[s]) if by_style[s] else 0):
        v = by_style[s]
        line("  %-8s  %6.2f        %d" % (s, np.mean(v), len(v)))

    # per-letter ranking of styles (1=closest ... 7=farthest), then avg rank + consistency
    line("\n  cross-letter CONSISTENCY (avg rank across letters; 1=closest/tightest, high=farthest/edge):")
    ranks = {s: [] for s in STYLES}
    for L in letters:
        sub = {s: np.mean([c["nearest"] for c in clips if c["letter"] == L and c["style"] == s] or [np.nan])
               for s in STYLES}
        order = sorted([s for s in STYLES if not np.isnan(sub[s])], key=lambda s: sub[s])
        for r, s in enumerate(order, 1):
            ranks[s].append(r)
    line("  style     avg-rank   std   (lower std = more lawful/consistent)")
    for s in sorted(STYLES, key=lambda s: np.mean(ranks[s]) if ranks[s] else 0):
        r = ranks[s]
        line("  %-8s  %5.2f     %4.2f" % (s, np.mean(r), np.std(r)))
    line("\n  READ: if slow/quiet sit at high avg-rank with LOW std across letters -> a physical parameter"
         " (articulation completeness/energy) lawfully pushes renditions to the manifold edge = structure in F(d|theta).")
    (ROOT / "research" / "functionals" / "exp08a_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
