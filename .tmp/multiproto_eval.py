"""Does MULTI-PROTOTYPE storage actually improve recognition? (user's A/B/C, done MULTI-TOKEN M+N so we can
also see cross-token interference). Read-only, offline, existing label-collapse .npy; NO capture, NO production.

Configs (templates per token):
  phoneme-only: M={mmm}, N={nnn}
  name-only   : M={em},  N={en}
  multi       : M={mmm+em}, N={nnn+en}
Leave-one-out TOKEN classification (M vs N) over all 32 samples; accuracy split by query FORM + M<->N confusion.
Chance = 50% (2 tokens). Reported for 24-dim (drop-C0) and 26-dim.
"""
import pathlib
import sys

ROOT = pathlib.Path(r"E:\personal_project_2.o\baby_ai")
sys.path.insert(0, str(ROOT))
import numpy as np
from infrastructure.acoustic import MfccDtwMatcher

M = MfccDtwMatcher(use_cmn=False)
DROP = [0, 13]
FORMS = {"m": ("mmm", "em"), "n": ("nnn", "en")}
TOKENS = ["m", "n"]
CONFIGS = {"phoneme-only": {"phoneme"}, "name-only": {"name"}, "multi": {"phoneme", "name"}}

data = []
for tok, (ph, nm) in FORMS.items():
    d = ROOT / "eval" / f"{tok}_labelcollapse_v1"
    for kind, form in (("phoneme", ph), ("name", nm)):
        for f in sorted(d.glob(f"{form}_*.npy")):
            data.append({"tok": tok, "kind": kind, "id": f.stem, "seq": np.load(f).astype("float32")})


def sl(a, drop):
    return np.delete(a, DROP, axis=1) if drop else a


def evaluate(drop, allowed):
    templ = [d for d in data if d["kind"] in allowed]
    res = {"phoneme": [0, 0], "name": [0, 0]}
    conf = {"m": {"m": 0, "n": 0}, "n": {"m": 0, "n": 0}}
    for q in data:
        qs = sl(q["seq"], drop)
        best_t, best = None, 1e9
        for t in TOKENS:
            cand = [d for d in templ if d["tok"] == t and d["id"] != q["id"]]
            if not cand:
                continue
            sc = min(M._dtw(qs, sl(d["seq"], drop)) for d in cand)
            if sc < best:
                best, best_t = sc, t
        ok = best_t == q["tok"]
        res[q["kind"]][0] += ok
        res[q["kind"]][1] += 1
        conf[q["tok"]][best_t] += 1
    return res, conf


for drop, tag in ((True, "24-dim (drop-C0)"), (False, "26-dim")):
    print(f"\n=== {tag}   (chance = 50%) ===")
    for cname, kinds in CONFIGS.items():
        res, conf = evaluate(drop, kinds)
        pa, na = res["phoneme"], res["name"]
        tc, tn = pa[0] + na[0], pa[1] + na[1]
        print(f"  {cname:12}: overall {tc}/{tn}={100*tc/tn:.0f}%  |  phoneme-Q {pa[0]}/{pa[1]}  name-Q {na[0]}/{na[1]}"
              f"  |  confusion M->{conf['m']} N->{conf['n']}")
