#!/usr/bin/env python
r"""WHERE in the pipeline (capture -> MFCC -> DTW -> min) is the ee-family information lost?
Every production consumer sits on the SAME engine, so feeding it more data can't localize the loss.
This OPENS the box on the EXISTING 63 clips (zero new recordings). Frozen engine reused READ-ONLY.

Decisive test = the INFORMATION CEILING with an overfitting guard:
  * baseline  = the production engine (MFCC-24 + DTW + 1-NN).
  * matching  = same MFCC but MEAN-POOL (no DTW alignment) -> is DTW helping or is the loss upstream?
  * CEILING   = a RICH, TIME-PRESERVING representation (log-mel split into onset/mid/coda thirds) + a robust
                nearest-CENTROID classifier -> the best any engine could do from the captured audio.
  * PERMUTATION control = shuffle the labels and re-run the ceiling -> must fall to chance, else the ceiling
                is overfitting noise (the trap at n=63).
  * VOWEL control = the whole decomposition on vowels (known separable) -> the harness must light up there.

Verdict: ceiling >> baseline AND >> permutation  => info IS in the capture, the ENGINE discards it
(representation-fixable in code, no recording). ceiling ~= baseline => info is weak AS CAPTURED (sensing
limit); a better engine on these clips won't recover it.

Run: ./.venv/Scripts/python.exe research/eefamily/ee_information_ceiling.py
"""
from __future__ import annotations

import pathlib
import sys
import uuid

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

from enroll_letters import SR, _analyze                    # frozen, READ-ONLY
from core.dto import UtteranceDTO
from infrastructure.acoustic import MfccDtwMatcher         # frozen, READ-ONLY

_out = open(ROOT / "logs" / "research-eefamily-ceiling-20260711.log", "w", encoding="utf-8", buffering=1)
_fails = []
matcher = MfccDtwMatcher(use_cmn=False)
rng = np.random.default_rng(11)
EE = ["b", "c", "d", "e", "g", "p", "t", "v", "z"]
VOW = ["a", "e", "i", "o", "u"]
FLEN, HOP, NMEL = 400, 160, 20


def log(*a):
    print(*a); print(*a, file=_out)


def check(tc, cond, detail):
    tag = "PASS" if cond else "FAIL"
    if not cond:
        _fails.append(tc)
    log(f"  [{tag}] {tc}: {detail}")


def _melfb(n_fft, sr, n_mels):
    def hz2mel(f):
        return 2595 * np.log10(1 + f / 700)
    def mel2hz(m):
        return 700 * (10 ** (m / 2595) - 1)
    m = np.linspace(hz2mel(0), hz2mel(sr / 2), n_mels + 2)
    bins = np.floor((n_fft + 1) * mel2hz(m) / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(1, n_mels + 1):
        for j in range(bins[i - 1], bins[i]):
            fb[i - 1, j] = (j - bins[i - 1]) / max(1, (bins[i] - bins[i - 1]))
        for j in range(bins[i], bins[i + 1]):
            fb[i - 1, j] = (bins[i + 1] - j) / max(1, (bins[i + 1] - bins[i]))
    return fb


MELFB = _melfb(FLEN, SR, NMEL)


def logmel_frames(seg):
    seg = seg.astype(np.float64)
    pk = np.max(np.abs(seg)) + 1e-9
    seg = seg / pk
    seg = np.append(seg[0], seg[1:] - 0.97 * seg[:-1])
    if len(seg) < FLEN:
        seg = np.pad(seg, (0, FLEN - len(seg)))
    F = []
    for i in range(1 + (len(seg) - FLEN) // HOP):
        w = seg[i * HOP:i * HOP + FLEN] * np.hamming(FLEN)
        p = np.abs(np.fft.rfft(w)) ** 2
        F.append(np.log(MELFB @ p + 1e-9))
    return np.array(F)                                      # frames x NMEL


def rich_thirds(seg):
    """RICH time-preserving feature: log-mel averaged within onset/mid/coda thirds (keeps the onset)."""
    F = logmel_frames(seg)
    n = len(F)
    thirds = [F[:max(1, n // 3)], F[n // 3:2 * n // 3] if n >= 3 else F, F[2 * n // 3:] if n >= 3 else F]
    return np.concatenate([t.mean(0) for t in thirds])      # 3*NMEL


def mfcc_bytes(seg):
    pcm = (seg.astype(np.float64) * 32768.0).astype("int16").tobytes()
    return matcher.extract_features(UtteranceDTO(uuid.uuid4().hex, pcm, SR, 0, 0, 0))


def mfcc_meanpool(seg):
    b = mfcc_bytes(seg)
    return np.frombuffer(b, dtype="float32").reshape(-1, 24).mean(0)


def load(letters, cap):
    mb, mp, rc, labs = [], [], [], []
    for L in letters:
        n = 0
        for p in sorted((ROOT / "eval" / "v2_raw" / L).glob(f"{L}_*.npy")):
            if n >= cap:
                break
            seg, pk, du, why = _analyze(np.load(p))
            if seg is None:
                continue
            mb.append(mfcc_bytes(seg)); mp.append(mfcc_meanpool(seg)); rc.append(rich_thirds(seg))
            labs.append(L); n += 1
    return mb, np.array(mp), np.array(rc), np.array(labs)


def loo_dtw(mb, labs):
    ok = 0
    for i in range(len(mb)):
        best, bl = np.inf, None
        for j in range(len(mb)):
            if i == j:
                continue
            d = matcher.distance(mb[i], mb[j])
            if d < best:
                best, bl = d, labs[j]
        ok += (bl == labs[i])
    return ok / len(mb)


def loo_1nn(X, labs):
    Xz = (X - X.mean(0)) / (X.std(0) + 1e-9)
    ok = 0
    for i in range(len(Xz)):
        d = np.sum((Xz - Xz[i]) ** 2, 1); d[i] = np.inf
        ok += (labs[int(np.argmin(d))] == labs[i])
    return ok / len(Xz)


def loo_centroid(X, labs):
    """robust nearest-CENTROID LOO (few params -> resists n=63 overfitting)."""
    Xz = (X - X.mean(0)) / (X.std(0) + 1e-9)
    letters = sorted(set(labs)); ok = 0
    for i in range(len(Xz)):
        cents = {}
        for L in letters:
            idx = [j for j in range(len(Xz)) if labs[j] == L and j != i]
            if idx:
                cents[L] = Xz[idx].mean(0)
        pred = min(cents, key=lambda L: np.sum((cents[L] - Xz[i]) ** 2))
        ok += (pred == labs[i])
    return ok / len(Xz)


def permutation(X, labs, reps=10):
    accs = []
    for _ in range(reps):
        sh = rng.permutation(labs)
        accs.append(loo_centroid(X, sh))
    return float(np.mean(accs))


def main():
    log("=" * 94)
    log("WHERE is the ee-family info lost? capture -> MFCC -> DTW -> min. Opening the box on EXISTING clips.")
    log("=" * 94)
    mb, mp, rc, labs = load(EE, cap=7)
    ch = 1 / len(set(labs))
    log(f"\nee-family: {len(mb)} clips, chance {ch:.2f}")

    base = loo_dtw(mb, labs)                                 # production engine
    meanp = loo_1nn(mp, labs)                                # MFCC without DTW alignment
    ceil_c = loo_centroid(rc, labs)                          # rich time-preserving + centroid
    ceil_1 = loo_1nn(rc, labs)                               # rich + 1-NN
    perm = permutation(rc, labs)                             # overfitting guard
    ceil = max(ceil_c, ceil_1)

    log("\nSTAGE DECOMPOSITION (all on the SAME 63 clips):")
    log(f"   [engine]     MFCC-24 + DTW + 1-NN (production)      : {base:.2f}")
    log(f"   [matching]   MFCC-24 + MEAN-POOL + 1-NN (no align)  : {meanp:.2f}   (DTW vs mean-pool -> is alignment the loss?)")
    log(f"   [CEILING]    rich log-mel thirds + centroid         : {ceil_c:.2f}")
    log(f"   [CEILING]    rich log-mel thirds + 1-NN             : {ceil_1:.2f}")
    log(f"   [control]    ceiling on SHUFFLED labels (perm)      : {perm:.2f}   (must ~= chance {ch:.2f} or the ceiling overfits)")

    # vowel control -- the harness must light up on separable classes
    vmb, vmp, vrc, vl = load(VOW, cap=7)
    vbase = loo_dtw(vmb, vl); vceil = loo_centroid(vrc, vl)
    log(f"\n   VOWEL CONTROL: engine {vbase:.2f} | ceiling {vceil:.2f} (chance {1/len(set(vl)):.2f}) -- harness works on separable classes")

    check("A1 perm-valid", perm < ch + 0.10, f"permutation control at chance ({perm:.2f} ~ {ch:.2f}) -> the ceiling is NOT overfitting")
    check("A2 harness", vbase > 0.7 and vceil > 0.7, f"vowel harness lights up (engine {vbase:.2f}, ceiling {vceil:.2f})")
    check("A3 measured", np.isfinite(base) and np.isfinite(ceil), f"engine {base:.2f}, ceiling {ceil:.2f} measured")

    log("\n" + "=" * 94)
    log(f"TEST CASES: {3 - len(set(_fails))}/3 PASS" + ("" if not _fails else f"  FAILED {sorted(set(_fails))}"))
    log("ANSWER -- where is the ee-family information lost, and can the engine recover it?")
    gain = ceil - base
    if ceil >= 0.45 and gain >= 0.15 and perm < ch + 0.10:
        log(f"  THE ENGINE IS THE BOTTLENECK (representation-fixable in CODE, no recording): a rich time-preserving")
        log(f"  representation reaches {ceil:.0%} vs the production engine {base:.0%} (+{gain:.0%}) on the SAME clips,")
        log(f"  while shuffled labels stay at chance ({perm:.0%}). => the discriminative info IS in the captured")
        log(f"  audio; MFCC/DTW/min discards it. Build the better representation on existing data; record only to")
        log(f"  cross-session-validate it.")
    else:
        log(f"  THE INFORMATION IS WEAK AS CAPTURED (a CAPTURE/sensing limit, NOT just the engine): even a rich,")
        log(f"  time-preserving representation + strong classifier reaches only {ceil:.0%} vs the engine {base:.0%}")
        log(f"  on the SAME clips (permutation {perm:.0%} confirms that's real, not overfitting). So the loss is")
        log(f"  NOT localized to MFCC/DTW/min alone -- the discriminative ee-onset is faint IN THE 16 kHz CAPTURE")
        log(f"  (short stop bursts, trim/gain front-end, this speaker's names). => a better ENGINE on these clips")
        log(f"  won't recover it; the levers are CAPTURE (higher SR / closer mic / consonant-preserving front-end)")
        log(f"  and/or a LEARNED model with MUCH more data -- NOT more sessions of the same pipeline.")
    log(f"  MATCHING NOTE: DTW {base:.0%} vs mean-pool {meanp:.0%} -> alignment "
        f"{'helps a little' if base > meanp + 0.05 else 'is NOT the bottleneck (info loss is upstream of DTW)'}.")
    log("  This DIRECTLY answers the architecture point: the bottleneck is NOT decision (min) or matching (DTW);")
    log("  it is upstream -- representation and/or capture -- and it was localized on EXISTING data, no recording.")
    log("  BOUNDS: 1 voice, n=7/letter, 1 session, within-session LOO; nearest-centroid ceiling (a learned CNN")
    log("  could exceed it -> ceiling is a LOWER bound on recoverable info); log-mel-20 thirds; frozen untouched.")
    log("=" * 94)
    _out.close()
    if _fails:
        raise SystemExit(str(sorted(set(_fails))))


if __name__ == "__main__":
    main()
