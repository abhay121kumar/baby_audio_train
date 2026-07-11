#!/usr/bin/env python
r"""EXP-01 compute stage: per-query MIN and MEAN DTW distance to every candidate token.
Isolated research (Box C). READ-ONLY on frozen recognizer + all DBs. Writes ONLY research/functionals/exp01_rows.tsv (E:).
Usage: exp01_R.py <golden|eh|v2raw> <tok,tok,...>   (chunked so each foreground call stays fast; see CHARTER).
Row format: clipname \t truth \t tok:min:mean \t tok:min:mean ...
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from infrastructure.acoustic import MfccDtwMatcher  # noqa: E402  (frozen, READ-ONLY)
from eval_golden import load_db  # noqa: E402

OUT = ROOT / "research" / "functionals" / "exp01_rows.tsv"
m = MfccDtwMatcher(use_cmn=False)


def emit(rows, cand):
    lines = []
    for name, truth, q in rows:
        dd = {t: [m.distance(q, tp) for tp in cand[t]] for t in cand}
        parts = [name, truth]
        for t in sorted(cand):
            parts.append("%s:%.2f:%.2f" % (t, min(dd[t]), sum(dd[t]) / len(dd[t])))
        lines.append("\t".join(parts))
    with open(OUT, "a") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote %d rows  src=%s toks=%s" % (len(lines), sys.argv[1], sys.argv[2]))


def main():
    src, toks = sys.argv[1], sys.argv[2].split(",")
    if src == "golden":
        cand = load_db(str(ROOT / "baby_state_learn.db"))
        rows = []
        for p in sorted((ROOT / "eval" / "golden_v1" / "clips").glob("*.npy")):
            truth = p.stem.split("_")[1]
            if truth in toks:
                rows.append((p.stem, truth, np.load(p).astype("float32").tobytes()))
        emit(rows, cand)
    elif src == "eh":
        cand = load_db(str(ROOT / "baby_state_stage_eh.db"))
        d = ROOT / "logs" / "debug-20260705-224057" / "all-mfcc"
        styles = ["normal", "low", "high", "quiet", "loud", "fast", "slow"]
        rows = []
        for t in toks:
            for st in styles:
                p = d / f"{t}_{st}.npy"
                if p.exists():
                    rows.append((f"{t}_{st}", t, np.load(p).astype("float32").tobytes()))
        emit(rows, cand)
    elif src == "v2raw":
        cand = load_db(str(ROOT / "baby_state_learn.db"))
        rows = []
        for t in toks:
            for p in sorted((ROOT / "eval" / "v2_raw" / t).glob("*.npy")):
                audio = np.load(p).astype("float32")
                feat = m.extract_features(audio)  # frozen extract, READ-ONLY
                rows.append((f"v2_{t}_{p.stem}", t, feat.astype("float32").tobytes()
                             if isinstance(feat, np.ndarray) else feat))
        emit(rows, cand)
    else:
        raise SystemExit("unknown src")


if __name__ == "__main__":
    main()
