"""L5C — Acoustic matcher benchmark: MFCC + DTW (Rule L4 default).

Measures match latency, peak RSS, and the separation margin between same-token (intra) and
different-token (inter) DTW distances — a clear margin means the matcher can discriminate tokens.
Usage:  python scripts/bench/bench_acoustic.py
"""
from __future__ import annotations

import json
import wave

from common import list_samples, peak_rss_mb, write_results


def _load_wav(path) -> tuple:
    import numpy as np  # type: ignore
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype("float32") / 32768.0
    return pcm, sr


def _mfcc(pcm, sr):
    import librosa  # type: ignore
    return librosa.feature.mfcc(y=pcm, sr=sr, n_mfcc=13).T   # (frames, 13)


def _dtw(a, b) -> float:
    import numpy as np  # type: ignore
    n, m = len(a), len(b)
    d = np.full((n + 1, m + 1), np.inf)
    d[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = float(np.linalg.norm(a[i - 1] - b[j - 1]))
            d[i, j] = cost + min(d[i - 1, j], d[i, j - 1], d[i - 1, j - 1])
    return float(d[n, m] / (n + m))


def _token(path) -> str:
    return path.stem.split("_")[0]


def main() -> None:
    import time
    samples = list_samples()
    if len(samples) < 2:
        raise SystemExit("Need ≥2 recorded samples — run record_samples.py first.")
    try:
        feats = {p: _mfcc(*_load_wav(p)) for p in samples}
    except ImportError:
        raise SystemExit("librosa/numpy not installed — see setup_env.ps1")

    intra, inter, latencies = [], [], []
    paths = list(feats)
    for i in range(len(paths)):
        for j in range(i + 1, len(paths)):
            t = time.perf_counter()
            dist = _dtw(feats[paths[i]], feats[paths[j]])
            latencies.append((time.perf_counter() - t) * 1000.0)
            (intra if _token(paths[i]) == _token(paths[j]) else inter).append(dist)

    mean = lambda xs: (sum(xs) / len(xs)) if xs else None
    intra_m, inter_m = mean(intra), mean(inter)
    result = {
        "matcher": "mfcc+dtw", "pairs": len(latencies),
        "match_latency_ms_mean": round(mean(latencies), 2) if latencies else None,
        "intra_token_mean": round(intra_m, 3) if intra_m else None,
        "inter_token_mean": round(inter_m, 3) if inter_m else None,
        "separation_margin": round(inter_m - intra_m, 3) if (intra_m and inter_m) else None,
        "peak_rss_mb": peak_rss_mb(),
    }
    path = write_results("acoustic_mfcc_dtw", result)
    print(json.dumps(result, indent=2))
    print(f"\nwrote {path}  (margin > 0 means tokens are separable)")


if __name__ == "__main__":
    main()
