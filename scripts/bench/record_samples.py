"""Record token samples from the mic for L5 (Rule T6/T8). Writes WAV + metadata JSON.

Usage (from the E-drive venv):  python scripts/bench/record_samples.py --takes 5
You speak each prompted token; samples land in tests/fixtures/audio/clean/.
"""
from __future__ import annotations

import argparse
import json
import wave

from common import SAMPLES_DIR, TEST_TOKENS


def record_one(token: str, take: int, seconds: float, sample_rate: int) -> None:
    import sounddevice as sd  # type: ignore

    input(f"  [{token}] take {take} — press Enter, then say '{token}' ...")
    audio = sd.rec(int(seconds * sample_rate), samplerate=sample_rate, channels=1, dtype="int16")
    sd.wait()

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    base = SAMPLES_DIR / f"{token}_{take}"
    with wave.open(str(base.with_suffix(".wav")), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)            # int16
        w.setframerate(sample_rate)
        w.writeframes(audio.tobytes())
    # Rule T8 — required metadata sidecar
    base.with_suffix(".json").write_text(json.dumps({
        "token": token, "take": take, "duration_s": seconds,
        "sample_rate": sample_rate, "noise_level": "clean",
        "expected_signal_type": "valid_speech",
    }, indent=2), encoding="utf-8")
    print(f"    saved {base.with_suffix('.wav').name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--takes", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=1.2)
    ap.add_argument("--sample-rate", type=int, default=16000)
    ap.add_argument("--tokens", nargs="*", default=TEST_TOKENS)
    args = ap.parse_args()

    try:
        import sounddevice  # noqa: F401
    except ImportError:
        raise SystemExit("sounddevice not installed — run scripts/bench/setup_env.ps1 first")

    print(f"Recording {len(args.tokens)} tokens × {args.takes} takes → {SAMPLES_DIR}")
    for token in args.tokens:
        for take in range(1, args.takes + 1):
            record_one(token, take, args.seconds, args.sample_rate)
    print("Done. Now run bench_stt.py / bench_acoustic.py.")


if __name__ == "__main__":
    main()
