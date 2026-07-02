r"""Interactive hearing calibration — proves whether Nexa can hear YOUR voice.

Loop (exactly the user's spec):
  1) it tells you a letter/word to say
  2) it records, shows a LIVE level meter, then prints what it heard
  3) it asks you to TYPE what you actually said
  4) it compares heard vs typed
  5) on mismatch it prints deep diagnostics (mic level / STT empty / misheard)
  6) repeat for each prompt; type 'q' to stop

Everything is written to ONE log file on E: (logs/calibration-<ts>.log) so it's fully traceable.
Records a FIXED window (not VAD-gated), so we can tell capture problems from recognition problems.
Run via scripts/run_calibrate.ps1 (sets E: caches; nothing on C:).
"""
from __future__ import annotations

import datetime
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))      # so `infrastructure.*` imports work when run by file path
LOGS = ROOT / "logs"
SR = 16000
RECORD_SECONDS = 3.0
PROMPTS = ["A", "B", "C", "M", "apple"]


class _Tee:
    """Mirror everything printed to the console into the single log file (Rule: one log, all output)."""
    def __init__(self, stream, fh):
        self._s, self._f = stream, fh

    def write(self, data):
        self._s.write(data)
        self._f.write(data.replace("\r", "\n"))
        self._f.flush()

    def flush(self):
        self._s.flush()
        self._f.flush()


def _normalize(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").strip().lower())


def _record(seconds: float):
    import numpy as np
    import sounddevice as sd
    frames = []

    def cb(indata, n, t, status):
        frames.append(indata.copy())
        e = float(np.sqrt(np.mean(indata[:, 0] ** 2)))
        bar = "#" * min(24, int(e * 500))
        print(f"\r   level [{bar:<24}] {e:.4f}   (speak!)", end="", flush=True)

    with sd.InputStream(samplerate=SR, channels=1, dtype="float32", callback=cb):
        sd.sleep(int(seconds * 1000))
    print()
    if not frames:
        return np.zeros(1, dtype="float32")
    return np.concatenate(frames)[:, 0].astype("float32")


def _stats(audio):
    import numpy as np
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
    speech_samples = int(np.sum(np.abs(audio) > 0.01))
    return peak, rms, speech_samples / SR


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    LOGS.mkdir(exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = LOGS / f"calibration-{ts}.log"
    fh = open(log_path, "w", encoding="utf-8")
    sys.stdout = _Tee(sys.stdout, fh)

    print(f"=== Nexa hearing calibration  ({ts}) ===")
    print(f"(log: {log_path})\n")

    import numpy as np  # noqa: F401
    from faster_whisper import WhisperModel
    print("Loading recognizer (faster-whisper tiny)...")
    model = WhisperModel("tiny", device="cpu", compute_type="int8")

    def transcribe(audio):
        segs = list(model.transcribe(audio, beam_size=1, language="en")[0])
        return "".join(s.text for s in segs).strip()

    # ---- PHASE 1: self-check with generated speech (no mic) ----
    print("\n--- self-check (generated voice -> recognizer) ---")
    try:
        from infrastructure.tts import Pyttsx3TTS
        tts = Pyttsx3TTS()
        for w in ["a", "b"]:
            pcm = tts.synthesize(w, {})
            sr = tts.sample_rate
            a = np.frombuffer(pcm, dtype=np.int16).astype("float32") / 32768.0
            if sr != SR:
                n = int(len(a) * SR / sr)
                a = np.interp(np.linspace(0, len(a), n, endpoint=False), np.arange(len(a)), a).astype("float32")
            heard = transcribe(a)
            print(f"   generated {w!r} -> recognizer heard {heard!r}")
        print("   (if these are empty, the recognizer struggles with single letters -> needs bigger model/acoustic)")
    except Exception as exc:
        print(f"   self-check skipped: {exc}")

    # ---- PHASE 2: interactive mic test ----
    print("\n--- now YOUR voice ---")
    matched = total = 0
    for target in PROMPTS:
        input(f'\nPress Enter, then say:  "{target}"  ...')
        print(f"   Recording {RECORD_SECONDS:.0f}s -- say \"{target}\" now:")
        audio = _record(RECORD_SECONDS)
        peak, rms, speech_s = _stats(audio)
        heard = transcribe(audio)
        total += 1
        print(f'   I HEARD: "{heard}"   [peak={peak:.4f} rms={rms:.4f} speech~{speech_s:.2f}s]')
        typed = input("   Type EXACTLY what you said: ").strip()
        ok = _normalize(heard) == _normalize(typed) and _normalize(typed) != ""
        if ok:
            matched += 1
            print("   RESULT: MATCH  ✓")
        else:
            print("   RESULT: MISMATCH  X")
            if peak < 0.01:
                print("   DIAGNOSIS: mic captured almost nothing -- your voice isn't reaching it")
                print("              (check Windows default input device + mic permission)")
            elif heard == "":
                print("   DIAGNOSIS: audio captured but recognizer returned empty -- too short / model too small")
            else:
                print(f"   DIAGNOSIS: misheard -- you said {typed!r}, it heard {heard!r} (accuracy)")
        print(f"   LOG target={target!r} heard={heard!r} typed={typed!r} match={ok} "
              f"peak={peak:.4f} rms={rms:.4f} speech_s={speech_s:.2f}")
        if input("   Enter = next,  q = stop: ").strip().lower() == "q":
            break

    print(f"\n=== SUMMARY: {matched}/{total} matched ===")
    print(f"(full log: {log_path})")
    fh.flush()


if __name__ == "__main__":
    main()
