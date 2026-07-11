#!/usr/bin/env python
r"""EXP-03b: DYNAMICAL law invariants CROSS-SESSION on eval/v2_raw (the user's named falsification set).
For each clip: extract features (frozen, READ-ONLY) -> DMD spectrum invariant (the 'law').
Test: cross-session 1-NN by letter (train on one session, classify another) for LAW vs DTW(points);
and session-stability of the invariant. Prints + writes exp03b_summary.txt (E:).
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from infrastructure.acoustic import MfccDtwMatcher  # noqa: E402

m = MfccDtwMatcher(use_cmn=False)
R = 5
OUT = []


def line(s):
    OUT.append(s); print(s)


class U:
    def __init__(self, f):
        self.pcm = (np.clip(f, -1, 1) * 32767).astype(np.int16).tobytes()


def feats(path):
    a = np.load(path).astype("float32")
    f = m.extract_features(U(a))
    if isinstance(f, (bytes, bytearray)):
        return np.frombuffer(f, np.float32).reshape(-1, 24)
    arr = np.asarray(f, dtype=np.float32)
    return arr.reshape(-1, 24) if arr.ndim == 1 else arr


def main():
    raw = ROOT / "eval" / "v2_raw"
    items = []  # dict: letter, session, traj
    for ld in sorted(raw.iterdir()):
        if not ld.is_dir():
            continue
        for p in sorted(ld.glob("*.npy")):
            parts = p.stem.split("_")
            sess = parts[1].split("-")[0] if len(parts) > 1 else "s0"
            items.append({"letter": ld.name, "session": sess, "traj": feats(p), "feat": None})
    for it in items:
        it["feat"] = it["traj"].astype("float32").tobytes()
    sessions = sorted({it["session"] for it in items})
    line("EXP-03b cross-session DYNAMICAL vs DTW on eval/v2_raw  n=%d  sessions=%s" % (len(items), sessions))
    line("per letter/session counts: " + str({(it["letter"], it["session"]): 0 for it in items and []}))
    from collections import Counter
    cnt = Counter((it["letter"], it["session"]) for it in items)
    line("counts " + ", ".join("%s/%s:%d" % (k[0], k[1], v) for k, v in sorted(cnt.items())))

    # shared PCA for DMD
    allf = np.vstack([it["traj"] for it in items])
    mu = allf.mean(0); _, _, Vt = np.linalg.svd(allf - mu, full_matrices=False); comps = Vt[:R]

    def inv(traj):
        Y = (traj - mu) @ comps.T
        if Y.shape[0] < R + 2:
            return None
        A = np.linalg.pinv(Y[:-1]) @ Y[1:]
        lam = np.linalg.eigvals(A).astype(complex)
        muc = np.log(lam + 1e-12); amu = np.abs(muc) + 1e-9
        return np.concatenate([np.sort(np.abs(lam))[::-1], np.sort(-np.real(muc) / amu)])

    for it in items:
        it["inv"] = inv(it["traj"])
    items = [it for it in items if it["inv"] is not None]

    # choose the two largest sessions as train/test
    from collections import Counter as C2
    sc = C2(it["session"] for it in items)
    top2 = [s for s, _ in sc.most_common(2)]
    if len(top2) < 2:
        line("need >=2 sessions; abort"); return
    A_sess, B_sess = top2
    A = [it for it in items if it["session"] == A_sess]
    B = [it for it in items if it["session"] == B_sess]
    line("\ncross-session: train=%s(%d)  test=%s(%d)" % (A_sess, len(A), B_sess, len(B)))

    def xsession(metric):
        correct = 0
        for q in B:
            if metric == "law":
                d = [np.linalg.norm(q["inv"] - a["inv"]) for a in A]
            else:
                d = [m.distance(q["feat"], a["feat"]) for a in A]
            if A[int(np.argmin(d))]["letter"] == q["letter"]:
                correct += 1
        return correct, len(B)

    lc, ln_ = xsession("law")
    dc, dn = xsession("dtw")
    chance = 100.0 / len({it["letter"] for it in items})
    line("  DTW(points) cross-session letter acc = %.1f%% (%d/%d)" % (100 * dc / dn, dc, dn))
    line("  LAW(DMD spectrum) cross-session acc  = %.1f%% (%d/%d)   [chance ~%.1f%%]" % (100 * lc / ln_, lc, ln_, chance))

    # Y vs I subset (the wall)
    def yi(metric):
        sub = [q for q in B if q["letter"] in ("y", "i")]
        cand = [a for a in A if a["letter"] in ("y", "i")]
        c = 0
        for q in sub:
            if metric == "law":
                d = [np.linalg.norm(q["inv"] - a["inv"]) for a in cand]
            else:
                d = [m.distance(q["feat"], a["feat"]) for a in cand]
            if cand[int(np.argmin(d))]["letter"] == q["letter"]:
                c += 1
        return c, len(sub)
    yl = yi("law"); yd = yi("dtw")
    line("  Y/I wall  DTW=%.0f%%(%d/%d)  LAW=%.0f%%(%d/%d)  [chance 50%%]"
         % (100 * yd[0] / max(yd[1], 1), yd[0], yd[1], 100 * yl[0] / max(yl[1], 1), yl[0], yl[1]))

    # session-stability of the invariant: same letter across sessions vs different letter same session
    within, across = [], []
    for a in A:
        for b in B:
            (within if a["letter"] == b["letter"] else across).append(np.linalg.norm(a["inv"] - b["inv"]))
    line("\n(S) invariant session-stability: within-letter(cross-sess)=%.3f  across-letter=%.3f  ratio=%.2f  (%s)"
         % (np.mean(within), np.mean(across), np.mean(within) / np.mean(across),
            "invariant" if np.mean(within) / np.mean(across) < 0.7 else "NOT invariant"))
    (ROOT / "research" / "functionals" / "exp03b_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
