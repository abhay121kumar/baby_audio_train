#!/usr/bin/env python
r"""Per-letter joint gate for the eh-family: which of S/F/L can adopt (0 golden regressions), which steals.
Read-only (in-memory dicts; writes nothing). Reuses eval_golden READ-ONLY."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

from eval_golden import load_db, load_csv, evaluate, weighted, BASELINE  # noqa: E402
from infrastructure.acoustic import MfccDtwMatcher  # noqa: E402

m = MfccDtwMatcher(use_cmn=False)
living = load_db(str(ROOT / "baby_state_learn.db"))
staging = load_db(str(ROOT / "baby_state_stage_eh.db"))
base = load_csv(BASELINE)

print("per-letter joint gate (living A E I O U W Y + ONE new letter):")
for L in ("s", "f", "l"):
    trial = {k: list(v) for k, v in living.items()}
    trial[L] = list(staging[L])
    res = evaluate(trial, m)
    regr = sorted(c for c in res if c in base and not res[c]["correct"] and base[c]["correct"])
    fixed = [c for c in res if c in base and res[c]["correct"] and not base[c]["correct"]]
    t1 = [c for c in regr if res[c]["tier"] == "T1"]
    wn, wd = weighted(res); bn, bd = weighted(base)
    ok = (not t1) and (wn / wd >= bn / bd - 1e-9)
    corr = sum(v["correct"] for v in res.values())
    print(f"  +{L.upper()}: golden {corr}/105  weighted {100*wn/wd:.1f}%  regressed={len(regr)} {regr}"
          f"  fixed={len(fixed)}  -> {'ADOPT (gate PASS)' if ok else 'DEFER (gate BLOCK)'}")
    # attribute each stolen clip to the thief letter
    for c in regr:
        import numpy as np
        q = np.load(ROOT / "eval" / "golden_v1" / "clips" / f"{c}.npy").astype("float32").tobytes()
        dnew = min(m.distance(q, b) for b in staging[L])
        print(f"      {c}: stolen by {L.upper()} at dist {dnew:.1f} (truth {base[c]['pred'] if False else c.split('_')[1].upper()})")
