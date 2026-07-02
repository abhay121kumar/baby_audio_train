"""Acoustic matcher — MFCC + DTW template matching (IAcousticMatcher, Rule L4).

Pure NumPy MFCC (no librosa/numba — lightweight, CPU-only). Preprocessing for robustness:
  - peak amplitude normalization (mic distance / speaking energy)
  - Cepstral Mean Normalization (mic / channel)
  - DTW alignment (speaking rate / duration)
Match takes the min DTW distance across a token's templates; confidence = exp(-gamma*distance).
Features are versioned (Rule L3). numpy imported lazily (Rule I1 — vendor stays in infrastructure).
"""
from __future__ import annotations

import math

from core.dto import AcousticTemplateDTO, MatchResultDTO, UtteranceDTO
from core.enums import FeatureType

_N_MFCC = 13
_FEAT_DIM = 24                 # MFCC(C1..12) + delta(C1..12). C0 & deltaC0 (energy) are DROPPED: C0 std
                               # was ~8.6x the other coeffs and DOMINATED the Euclidean DTW cost (energy-
                               # matching, not vowel-matching). Dropping it: golden top-1 88->100, E 18/21->21/21.
_FEATURE_VERSION = 3           # v3 = C0/deltaC0 dropped (24-dim). v2 templates must be migrated (sliced).


class MfccDtwMatcher:
    def __init__(self, gamma: float = 0.15, sample_rate: int = 16000,
                 n_fft: int = 400, hop: int = 160, n_mels: int = 26,
                 use_cmn: bool = True) -> None:
        self._gamma = gamma
        self._sr = sample_rate
        self._n_fft = n_fft
        self._hop = hop
        self._n_mels = n_mels
        # Cepstral Mean Normalization: good for non-stationary speech (words/sentences) — removes a
        # constant channel/mic tilt. But for SUSTAINED isolated vowels every frame is ~identical, so
        # CMN subtracts away the very formant structure that identifies the vowel. So it's a TOGGLE:
        # default ON (keep for the future word/sentence pipeline); the vowel stage passes use_cmn=False.
        self._use_cmn = use_cmn
        self._melfb = None
        self._dct = None

    # ── IAcousticMatcher ──────────────────────────────────────────────────────
    def extract_features(self, utterance: UtteranceDTO) -> bytes:
        import numpy as np
        sig = np.frombuffer(utterance.pcm, dtype=np.int16).astype(np.float32) / 32768.0
        peak = float(np.max(np.abs(sig))) if sig.size else 0.0
        if peak > 0:
            sig = sig / peak                      # amplitude normalization
        mfcc = self._mfcc(sig)
        feat = np.concatenate([mfcc, self._delta(mfcc)], axis=1)   # MFCC + ΔMFCC (2*_N_MFCC = 26)
        feat = np.delete(feat, [0, _N_MFCC], axis=1)               # drop C0 + ΔC0 (energy) -> _FEAT_DIM (24)
        return feat.astype("float32").tobytes()

    @staticmethod
    def _delta(m):
        import numpy as np
        pad = np.pad(m, ((1, 1), (0, 0)), mode="edge")
        return (pad[2:] - pad[:-2]) / 2.0

    def match(self, features: bytes, templates: list[AcousticTemplateDTO]) -> MatchResultDTO:
        import numpy as np
        query = np.frombuffer(features, dtype="float32").reshape(-1, _FEAT_DIM)
        best_token, best_id, best = None, None, float("inf")
        for tpl in templates:
            if tpl.feature_type is not FeatureType.MFCC:
                continue
            cand = np.frombuffer(tpl.vector_blob, dtype="float32").reshape(-1, _FEAT_DIM)
            dist = self._dtw(query, cand)
            if dist < best:
                best, best_token, best_id = dist, tpl.token_id, tpl.template_id
        conf = math.exp(-self._gamma * best) if best != float("inf") else 0.0
        return MatchResultDTO(best_token, best if best != float("inf") else 0.0,
                              conf, best_id, FeatureType.MFCC, _FEATURE_VERSION)

    def distance(self, features_a: bytes, features_b: bytes) -> float:
        """DTW distance between two stored MFCC feature blobs (for enrollment diagnostics)."""
        import numpy as np
        a = np.frombuffer(features_a, dtype="float32").reshape(-1, _FEAT_DIM)
        b = np.frombuffer(features_b, dtype="float32").reshape(-1, _FEAT_DIM)
        return self._dtw(a, b)

    # ── MFCC (pure numpy) ─────────────────────────────────────────────────────
    def _mfcc(self, sig):
        import numpy as np
        if sig.size < self._n_fft:
            sig = np.pad(sig, (0, self._n_fft - sig.size))
        sig = np.append(sig[0], sig[1:] - 0.97 * sig[:-1])           # pre-emphasis
        n_fft, hop = self._n_fft, self._hop
        n_frames = max(1, 1 + (len(sig) - n_fft) // hop)
        idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
        idx = np.clip(idx, 0, len(sig) - 1)
        frames = sig[idx] * np.hamming(n_fft)
        power = (np.abs(np.fft.rfft(frames, n_fft)) ** 2) / n_fft
        mel = power @ self._mel_filterbank().T
        log_mel = np.log(np.maximum(mel, 1e-10))
        mfcc = log_mel @ self._dct_matrix().T                        # (frames, n_mfcc)
        if self._use_cmn:
            mfcc = mfcc - mfcc.mean(axis=0, keepdims=True)           # CMN (toggle: off for sustained vowels)
        return mfcc

    def _mel_filterbank(self):
        import numpy as np
        if self._melfb is not None:
            return self._melfb
        n_fft, n_mels, sr = self._n_fft, self._n_mels, self._sr
        hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
        mel2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
        pts = mel2hz(np.linspace(hz2mel(0), hz2mel(sr / 2), n_mels + 2))
        bins = np.floor((n_fft + 1) * pts / sr).astype(int)
        fb = np.zeros((n_mels, n_fft // 2 + 1))
        for m in range(1, n_mels + 1):
            l, c, r = bins[m - 1], bins[m], bins[m + 1]
            for k in range(l, c):
                if c > l:
                    fb[m - 1, k] = (k - l) / (c - l)
            for k in range(c, r):
                if r > c:
                    fb[m - 1, k] = (r - k) / (r - c)
        self._melfb = fb
        return fb

    def _dct_matrix(self):
        import numpy as np
        if self._dct is not None:
            return self._dct
        n = self._n_mels
        d = np.zeros((_N_MFCC, n))
        for k in range(_N_MFCC):
            d[k] = np.cos(np.pi * k / n * (np.arange(n) + 0.5))
        self._dct = d
        return d

    @staticmethod
    def _dtw(a, b) -> float:
        import numpy as np
        n, m = len(a), len(b)
        d = np.full((n + 1, m + 1), np.inf)
        d[0, 0] = 0.0
        for i in range(1, n + 1):
            ai = a[i - 1]
            row, prev = d[i], d[i - 1]
            for j in range(1, m + 1):
                cost = float(np.linalg.norm(ai - b[j - 1]))
                row[j] = cost + min(prev[j], row[j - 1], prev[j - 1])
        return float(d[n, m] / (n + m))
