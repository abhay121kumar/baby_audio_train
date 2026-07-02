"""L5A — STT benchmark. Measures cold start, short-utterance latency, peak RSS, accuracy.

Usage:  python scripts/bench/bench_stt.py --candidate faster-whisper --model tiny
Requires recorded samples (record_samples.py) and the candidate installed in the E-drive venv.
"""
from __future__ import annotations

import argparse
import json
import time

from common import list_samples, peak_rss_mb, percentile, write_results


def _expected_token(wav_path) -> str:
    meta = wav_path.with_suffix(".json")
    if meta.exists():
        return json.loads(meta.read_text(encoding="utf-8")).get("token", "")
    return wav_path.stem.split("_")[0]


def bench_faster_whisper(model_size: str) -> dict:
    from faster_whisper import WhisperModel  # type: ignore

    t0 = time.perf_counter()
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    cold_start_ms = (time.perf_counter() - t0) * 1000.0

    latencies, correct, total = [], 0, 0
    for wav in list_samples():
        expected = _expected_token(wav).lower()
        t = time.perf_counter()
        segments, _ = model.transcribe(str(wav), beam_size=1, language="en")
        text = "".join(s.text for s in segments).strip().lower()
        latencies.append((time.perf_counter() - t) * 1000.0)
        total += 1
        if expected and expected in text:
            correct += 1

    return {
        "candidate": "faster-whisper", "model": model_size,
        "cold_start_ms": round(cold_start_ms, 1),
        "short_utt_p50_ms": percentile(latencies, 50),
        "short_utt_p95_ms": percentile(latencies, 95),
        "peak_rss_mb": peak_rss_mb(),
        "accuracy": (correct / total) if total else None,
        "samples": total,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default="faster-whisper", choices=["faster-whisper"])
    ap.add_argument("--model", default="tiny")
    args = ap.parse_args()

    if not list_samples():
        raise SystemExit("No samples — run record_samples.py first.")

    try:
        result = bench_faster_whisper(args.model)
    except ImportError:
        raise SystemExit(f"'{args.candidate}' not installed — see setup_env.ps1")

    path = write_results(f"stt_{args.candidate}_{args.model}", result)
    print(json.dumps(result, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
