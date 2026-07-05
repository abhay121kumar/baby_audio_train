#!/usr/bin/env python
r"""V2-feat experiment #1 (ISOLATED, offline, no mic) — does HANDCRAFTED consonant-aware feature
separate Y from I better than the frozen 24-dim MFCC?

Rule 11 isolation: reads raw audio from eval/v2_raw/ (Rule-30 V2 exception dir), reuses the FROZEN
primitives READ-ONLY (enroll_letters._analyze 2B/2C trim; matcher framing constants + extract_features
for the MFCC baseline; matcher._dtw for MFCC distance). Writes NOTHING to any DB or frozen file.

Method: leave-one-out 1-NN (Y vs I; chance = 50%) under each feature set:
  (A) BASELINE  = frozen 24-dim MFCC + length-normalized DTW  (what V1 uses)
  (B) V2-FEAT   = per-frame [ZCR, spectral centroid, spectral flux, spectral bandwidth, log-energy],
                  z-scored per dim across the pool, + the SAME length-normalized DTW
  (C) MFCC + V2-FEAT concatenated (z-scored) + DTW

HONEST LIMITS printed by the script: n per class, single-session leakage risk. Directional only.
"""
from __future__ import annotations

import pathlib
import sys
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from enroll_letters import SR, _analyze  # noqa: E402 -- frozen capture primitive, READ-ONLY
from core.dto import UtteranceDTO  # noqa: E402
from infrastructure.acoustic import MfccDtwMatcher, _FEAT_DIM  # noqa: E402 -- frozen, READ-ONLY

SESSION = "20260704-000150"           # the clean matched 7Y+7I set (exclude old y_*_1 pre-fix clips)
N_FFT, HOP = 400, 160                  # == matcher framing (25ms / 10ms @ 16k), for handcrafted parity

matcher = MfccDtwMatcher(use_cmn=False)   # vowel-stage parity


# ── framing (mirror matcher._mfcc framing, pre-emphasis + hamming) ────────────
def _frames(sig):
    if sig.size < N_FFT:
        sig = np.pad(sig, (0, N_FFT - sig.size))
    sig = np.append(sig[0], sig[1:] - 0.97 * sig[:-1])           # pre-emphasis (same as matcher)
    n = max(1, 1 + (len(sig) - N_FFT) // HOP)
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    idx = np.clip(idx, 0, len(sig) - 1)
    return sig[idx] * np.hamming(N_FFT), sig


def handcrafted(seg):
    """Per-frame [ZCR, spectral centroid, spectral flux, spectral bandwidth, log-energy]."""
    frames, pre = _frames(np.asarray(seg, dtype=np.float64))
    mag = np.abs(np.fft.rfft(frames, N_FFT))                     # (frames, bins)
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / SR)                     # (bins,)
    eps = 1e-10
    # ZCR per frame (on the pre-emphasized framed signal)
    zcr = np.mean(np.abs(np.diff(np.sign(frames), axis=1)) > 0, axis=1)
    # spectral centroid + bandwidth
    msum = mag.sum(axis=1) + eps
    centroid = (mag * freqs).sum(axis=1) / msum
    bandwidth = np.sqrt((mag * (freqs[None, :] - centroid[:, None]) ** 2).sum(axis=1) / msum)
    # spectral flux (L2 of positive magnitude change vs previous frame)
    dmag = np.diff(mag, axis=0, prepend=mag[:1])
    flux = np.sqrt((np.maximum(dmag, 0.0) ** 2).sum(axis=1))
    # log frame energy
    energy = np.log(np.maximum((frames ** 2).sum(axis=1), eps))
    return np.stack([zcr, centroid, flux, bandwidth, energy], axis=1)   # (frames, 5)


def mfcc_feat(seg):
    pcm = (np.asarray(seg, dtype="float32") * 32768.0).astype("int16").tobytes()
    dur_ms = int(len(seg) / SR * 1000)
    blob = matcher.extract_features(UtteranceDTO(uuid.uuid4().hex, pcm, SR, 0, dur_ms, dur_ms))
    return np.frombuffer(blob, dtype="float32").reshape(-1, _FEAT_DIM)


def _dtw(a, b):
    return MfccDtwMatcher._dtw(a, b)


def load_clips():
    clips = []   # (label, name, seg)
    for lab in ("y", "i"):
        for p in sorted((ROOT / "eval" / "v2_raw" / lab).glob(f"{lab}_{SESSION}_*.npy")):
            raw = np.load(p)
            seg, peak, dur, reasons = _analyze(raw)      # frozen 2B/2C trim, READ-ONLY
            if seg is None:
                print(f"  SKIP {p.name}: {reasons}")
                continue
            clips.append((lab, p.stem, np.asarray(seg, dtype=np.float64)))
    return clips


def zscore_stack(mats):
    """Per-dimension z-score using the pooled frame statistics (so unlike-scaled dims are comparable)."""
    allf = np.vstack(mats)
    mu, sd = allf.mean(axis=0), allf.std(axis=0) + 1e-8
    return [(m - mu) / sd for m in mats]


def loo(labels, mats):
    """Leave-one-out 1-NN by DTW; return (accuracy, per-item correct list)."""
    n = len(labels)
    D = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = _dtw(mats[i], mats[j])
    correct = []
    for i in range(n):
        j = int(np.argmin(D[i]))               # nearest OTHER clip (diagonal is inf)
        correct.append(labels[j] == labels[i])
    return sum(correct) / n, correct


def main():
    clips = load_clips()
    labels = [c[0] for c in clips]
    names = [c[1] for c in clips]
    ny, ni = labels.count("y"), labels.count("i")
    print(f"V2-feat experiment #1  (Y vs I; chance = 50%)")
    print(f"  clips: Y={ny}  I={ni}  (session {SESSION}, single-session -> DIRECTIONAL only, leakage risk)\n")

    mfcc = [mfcc_feat(c[2]) for c in clips]
    hand = zscore_stack([handcrafted(c[2]) for c in clips])
    # concat requires equal frame counts per clip (they are: same framing) -> stack along feature axis
    both = [np.concatenate([m, h], axis=1) for m, h in zip(zscore_stack(mfcc), hand)]

    for tag, mats in (("(A) MFCC 24d [frozen baseline]", mfcc),
                      ("(B) V2-feat 5d [ZCR/centroid/flux/bw/energy]", hand),
                      ("(C) MFCC+V2-feat concat", both)):
        acc, correct = loo(labels, mats)
        wrong = [names[i] for i in range(len(names)) if not correct[i]]
        print(f"{tag}\n    LOO 1-NN accuracy = {acc*100:.1f}%   ({sum(correct)}/{len(correct)})"
              f"   wrong: {wrong or 'none'}")
    print("\nHONEST: n small + single-session leakage -> read as World-1(signal recoverable)/World-2 "
          "DIRECTION only; a 2nd-session held-out split is required to conclude (Rule 11/F008).")


if __name__ == "__main__":
    main()
