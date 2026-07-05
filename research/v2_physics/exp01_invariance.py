#!/usr/bin/env python
r"""V2-physics EXP-01 — the INVARIANCE test (assumptions A1/A2/A3). ISOLATED (see CHARTER.md).

Question: which representation keeps what is CONSTANT about a letter while ignoring HOW it was said?
Metric per representation f, over the 7-letter x 7-rendition set (session 105511):
    within(L) = mean pairwise dist among L's renditions      (small = invariant to rendition)
    between   = mean pairwise dist across different letters   (large = separates letters)
    invariance ratio = between / within                       (higher = better)
Representations: MFCC (current, mean-pool 24d) vs FORMANT (F1/F2/F3 + F2-onset + F2-slope, pure-numpy LPC).
Reads ONLY eval/v2_raw + frozen primitives READ-ONLY. Writes logs/research-exp01-<one>.log (E:)."""
from __future__ import annotations

import pathlib
import sys
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from enroll_letters import SR, _analyze  # noqa: E402 -- frozen, READ-ONLY
from core.dto import UtteranceDTO  # noqa: E402
from infrastructure.acoustic import MfccDtwMatcher, _FEAT_DIM  # noqa: E402

OUT = open(ROOT / "logs" / "research-exp01-20260705.log", "w", encoding="utf-8", buffering=1)


def log(*a):
    print(*a); print(*a, file=OUT)


matcher = MfccDtwMatcher(use_cmn=False)
SESSION = "20260704-105511"
LETTERS = ["a", "e", "i", "o", "u", "w", "y"]
NFFT, HOP, LPC_ORDER = 400, 160, 16


def levinson(r, order):
    a = np.zeros(order + 1); a[0] = 1.0; e = r[0]
    if e <= 0:
        return a
    for i in range(1, order + 1):
        acc = r[i] + sum(a[j] * r[i - j] for j in range(1, i))
        k = -acc / e
        a[1:i] = a[1:i] + k * a[1:i][::-1]; a[i] = k; e *= (1 - k * k)
        if e <= 0:
            break
    return a


def formants(seg):
    sig = np.asarray(seg, np.float64)
    if sig.size < NFFT:
        sig = np.pad(sig, (0, NFFT - sig.size))
    n = 1 + (len(sig) - NFFT) // HOP
    F1, F2, F3 = [], [], []
    for i in range(n):
        w = sig[i * HOP:i * HOP + NFFT] * np.hamming(NFFT)
        w = np.append(w[0], w[1:] - 0.97 * w[:-1])
        r = np.correlate(w, w, "full")[NFFT - 1:NFFT - 1 + LPC_ORDER + 1]
        if r[0] == 0:
            continue
        roots = np.roots(levinson(r, LPC_ORDER))
        fs = sorted(np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi)
                    for z in roots if np.imag(z) > 0.01
                    and 90 < np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi) < 4000
                    and -0.5 * (SR / np.pi) * np.log(np.abs(z) + 1e-12) < 500)
        F1.append(fs[0] if len(fs) > 0 else np.nan)
        F2.append(fs[1] if len(fs) > 1 else np.nan)
        F3.append(fs[2] if len(fs) > 2 else np.nan)
    F1, F2, F3 = np.array(F1), np.array(F2), np.array(F3)
    k = max(1, len(F2) // 3)
    def m(x): return float(np.nanmean(x)) if x.size and not np.all(np.isnan(x)) else 0.0
    o2, m2 = m(F2[:k]), m(F2[k:2 * k])
    return np.array([m(F1), m(F2), m(F3), o2, m2 - o2])


def mfcc_pool(seg):
    pcm = (np.asarray(seg, "float32") * 32768.0).astype("int16").tobytes()
    ms = int(len(seg) / SR * 1000)
    b = matcher.extract_features(UtteranceDTO(uuid.uuid4().hex, pcm, SR, 0, ms, ms))
    return np.frombuffer(b, "float32").reshape(-1, _FEAT_DIM).mean(0)


def load():
    data = {}
    for L in LETTERS:
        clips = []
        for p in sorted((ROOT / "eval" / "v2_raw" / L).glob(f"{L}_{SESSION}_*.npy")):
            seg, peak, dur, why = _analyze(np.load(p))
            if seg is not None:
                clips.append(np.asarray(seg, np.float64))
        data[L] = clips
    return data


def invariance(feats_by_letter):
    # z-score across the whole pool so unlike-scaled dims are comparable
    allv = np.vstack([v for vs in feats_by_letter.values() for v in vs])
    mu, sd = allv.mean(0), allv.std(0) + 1e-9
    Z = {L: [(v - mu) / sd for v in vs] for L, vs in feats_by_letter.items()}
    within = []
    for L, vs in Z.items():
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                within.append(np.linalg.norm(vs[i] - vs[j]))
    Ls = list(Z)
    between = []
    for a in range(len(Ls)):
        for b in range(a + 1, len(Ls)):
            for u in Z[Ls[a]]:
                for v in Z[Ls[b]]:
                    between.append(np.linalg.norm(u - v))
    wi, be = float(np.mean(within)), float(np.mean(between))
    # per-letter within (which letters are self-consistent vs scattered)
    perL = {L: float(np.mean([np.linalg.norm(vs[i] - vs[j])
                              for i in range(len(vs)) for j in range(i + 1, len(vs))])) for L, vs in Z.items()}
    return wi, be, be / wi, perL


def main():
    data = load()
    log(f"letters {LETTERS}  renditions/letter: " + ", ".join(f"{L}={len(v)}" for L, v in data.items()) + "\n")
    for name, fn in (("MFCC (current, mean-pool 24d)", mfcc_pool),
                     ("FORMANT (F1/F2/F3 + F2-onset + F2-slope)", formants)):
        feats = {L: [fn(s) for s in clips] for L, clips in data.items()}
        wi, be, ratio, perL = invariance(feats)
        log(f"{name}")
        log(f"   within(avg) {wi:.2f}   between(avg) {be:.2f}   INVARIANCE RATIO = {ratio:.3f}")
        log("   per-letter within (smaller = more rendition-invariant): "
            + "  ".join(f"{L}:{perL[L]:.2f}" for L in LETTERS) + "\n")
    log("Higher invariance ratio = representation keeps letter identity while ignoring rendition.")
    log("n=49, 1 speaker, 1 session -> DIRECTIONAL; the MFCC-vs-FORMANT comparison is the result.")
    log("DONE")


if __name__ == "__main__":
    main()
