#!/usr/bin/env python
r"""RCA for the 52.4% Y/I/O benchmark — separate STRUCTURE from TEMPLATE-RECENCY (2026-07-04).

Fact A: golden gate on this exact staging pool = 100/105 (all 21 frozen I clips correct).
Fact B: live I collapsed to 1/7 minutes after Y was trained (same voice-state as Y's templates).

H1 (advisors): Y/W structurally annihilate I -> ANY session's I clips should now collapse.
H2 (recency+drift): fresh Y templates over-attract SAME-STATE queries; other sessions' I clips survive.

Test: classify the MORNING session's raw clips (105511: i/y/o, captured BEFORE Y existed, different
voice-state) and the MIDNIGHT session's (000150: i/y) against the CURRENT staging pool (y5 included).
Also: advisor-2's LOCAL DENSITY on today's failures — parse wrong-dumps stage-4 tables and count
templates within 2.0 DTW of the winner. ISOLATED, offline, read-only.
"""
from __future__ import annotations

import pathlib
import re
import sys
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from enroll_letters import SR, _analyze  # noqa: E402 -- frozen, READ-ONLY
from core.dto import UtteranceDTO  # noqa: E402
from infrastructure.acoustic import MfccDtwMatcher, _FEAT_DIM  # noqa: E402 -- frozen, READ-ONLY
from eval_golden import load_db  # noqa: E402

matcher = MfccDtwMatcher(use_cmn=False)


def feat(seg):
    pcm = (np.asarray(seg, dtype="float32") * 32768.0).astype("int16").tobytes()
    ms = int(len(seg) / SR * 1000)
    blob = matcher.extract_features(UtteranceDTO(uuid.uuid4().hex, pcm, SR, 0, ms, ms))
    return np.frombuffer(blob, dtype="float32").reshape(-1, _FEAT_DIM)


def fast_dtw(A, B):
    C = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    n, m = C.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        Di, Dp, Ci = D[i], D[i - 1], C[i - 1]
        for j in range(1, m + 1):
            Di[j] = Ci[j - 1] + min(Dp[j], Di[j - 1], Dp[j - 1])
    return float(D[n, m] / (n + m))


def main():
    pool = {k.lower(): [np.frombuffer(b, "float32").reshape(-1, _FEAT_DIM) for b in v]
            for k, v in load_db(str(ROOT / "baby_state_stage.db")).items()}
    print(f"staging pool: {{{', '.join(f'{t}:{len(v)}' for t, v in sorted(pool.items()))}}}\n")

    print("CROSS-SESSION TEST  (raw clips from OTHER sessions vs the current Y-bearing pool)")
    for sess, letters in (("20260704-105511", ("i", "y", "o")), ("20260704-000150", ("i", "y"))):
        for lab in letters:
            rows, ok = [], 0
            for p in sorted((ROOT / "eval" / "v2_raw" / lab).glob(f"{lab}_{sess}_*.npy")):
                seg, peak, dur, why = _analyze(np.load(p))
                if seg is None:
                    continue
                m = feat(np.asarray(seg, np.float64))
                ds = sorted(((min(fast_dtw(m, t) for t in tpls), tok) for tok, tpls in pool.items()))
                win = ds[0][1]
                ok += (win == lab)
                rows.append(f"{p.stem.split('_')[-1]}:{win.upper()}{'' if win == lab else '!'}")
            print(f"  {sess}  {lab.upper()}: {ok}/{len(rows)}   [{' '.join(rows)}]")
    print()

    # ---- advisor-2 LOCAL DENSITY on today's 10 wrong trials (from wrong-dumps stage-4 tables) ----
    dump = ROOT / "logs" / "debug-20260704-112644" / "wrong-dumps.log"
    if dump.exists():
        print("LOCAL DENSITY at today's failures (templates within 2.0 DTW of the winner):")
        block = None
        for line in open(dump, encoding="utf-8"):
            mhead = re.match(r"=== WRONG: prompt=(\w+) style=(\w+) heard=(\w+)", line)
            if mhead:
                if block:
                    _report(block)
                block = {"who": f"{mhead.group(1)}:{mhead.group(2)}->{mhead.group(3)}", "d": []}
            mrow = re.match(r"\s+([A-Z]+:\w+)\s+([\d.]+)$", line.rstrip())
            if mrow and block is not None:
                block["d"].append((float(mrow.group(2)), mrow.group(1)))
        if block:
            _report(block)


def _report(block):
    ds = sorted(block["d"])
    if not ds:
        return
    win = ds[0][0]
    close = [f"{name}({d:.1f})" for d, name in ds if d - win <= 2.0]
    print(f"  {block['who']:22} winner {ds[0][1]} {win:.1f}   {len(close)} templates within 2.0: "
          + " ".join(close[:6]))


if __name__ == "__main__":
    main()
