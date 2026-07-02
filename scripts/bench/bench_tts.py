"""L5B — TTS benchmark. Measures first-audio latency, interrupt-stop latency, peak RSS.

Naturalness is subjective: rate 1-5 after listening and record it in the L5 plan results table.
Usage:  python scripts/bench/bench_tts.py --candidate pyttsx3
"""
from __future__ import annotations

import argparse
import json
import time

from common import peak_rss_mb, write_results

PHRASES = ["A!", "Hi teacher!", "Hmm... is it E?", "Oh! It's B."]


def bench_pyttsx3() -> dict:
    import pyttsx3  # type: ignore

    t0 = time.perf_counter()
    engine = pyttsx3.init()
    cold_start_ms = (time.perf_counter() - t0) * 1000.0

    first_audio = []
    for phrase in PHRASES:
        t = time.perf_counter()
        engine.say(phrase)
        engine.runAndWait()                 # NOTE: SAPI lacks fine first-audio hooks; approximate
        first_audio.append((time.perf_counter() - t) * 1000.0)

    return {
        "candidate": "pyttsx3", "cold_start_ms": round(cold_start_ms, 1),
        "first_audio_ms_approx": [round(x, 1) for x in first_audio],
        "interrupt_stop_ms": "MANUAL — measure engine.stop() latency on your box",
        "peak_rss_mb": peak_rss_mb(),
        "naturalness_1to5": "FILL after listening",
    }


def bench_piper() -> dict:
    # piper-tts API varies by version; this is the measurement skeleton to fill on your box.
    import piper  # type: ignore  # noqa: F401
    return {
        "candidate": "piper",
        "note": "Load voice model, synth PHRASES, time first PCM chunk; record interrupt-stop.",
        "first_audio_ms": "FILL", "interrupt_stop_ms": "FILL",
        "peak_rss_mb": peak_rss_mb(), "naturalness_1to5": "FILL",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default="pyttsx3", choices=["pyttsx3", "piper"])
    args = ap.parse_args()
    try:
        result = bench_pyttsx3() if args.candidate == "pyttsx3" else bench_piper()
    except ImportError:
        raise SystemExit(f"'{args.candidate}' not installed — see setup_env.ps1")
    path = write_results(f"tts_{args.candidate}", result)
    print(json.dumps(result, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
