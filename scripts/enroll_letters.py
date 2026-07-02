r"""Guided, explicit letter enrollment for Nexa (acoustic templates, MFCC+DTW).

Explicit step-by-step prompts + confirmations, richer debug visibility:
  - session header, per-sample numbering, visual level meter
  - quality classification WITH reasons (peak/duration), explicit retry reasons (showing real peak)
  - per-letter completion summary (avg peak/duration, template consistency, best/worst sample)
  - final summary + per-letter DTW spread + a leave-one-out SEPARABILITY check (will recognition work?)

The speech run is trimmed with a RELATIVE threshold (max(ABS_FLOOR, REL_K*peak)) so faint/slow vowels
keep their body (Step 2B/2C, 2026-06-30; the old fixed 0.012 chopped them to fragments), with a relaxed
300ms gap and an anti-chop floor that widens to the full voiced span. Old templates for each letter are
cleared first. Stored in baby_state.db (E:). Mirrored to logs/enroll-<ts>.log. numpy/sounddevice via venv.
"""
from __future__ import annotations

import datetime
import pathlib
import sys
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SR = 16000
GAIN = 5.0
THRESHOLD = 0.012            # meter scaling + post-trim peak reject (absolute floor for "is there speech at all")
RECORD_SECONDS = 1.8
SAMPLES_PER_LETTER = 5
MIN_SPEECH_S = 0.12
MAX_SPEECH_S = 0.9
# ── front-end segmentation (Step 2B/2C, 2026-06-30) — RELATIVE, scale-invariant (Rule 10). ──────────
# The old fixed absolute threshold (0.012) chopped FAINT slow vowels to fragments (body fell below it).
# Speech boundary is now max(ABS_FLOOR, REL_K*peak): scales with the clip's own loudness, with a floor
# so true silence is still rejected. Starting values — to be validated by benchmark #7, not data-derived
# (raw audio isn't stored, Rule 30), so they are honest defaults, not provenance-backed thresholds.
REL_K = 0.12                 # speech = >12% of THIS clip's peak (mic-distance / AGC / device invariant)
ABS_FLOOR = 0.006            # ...but never below this (rejects silence/low noise)
GAP_S = 0.30                 # 2C: tolerate internal dips up to 300ms (was 0.15 -> chopped slow vowels)
MIN_RETAINED_S = 0.30        # 2C: if the trimmed run is shorter, widen to the full voiced span (anti-chop)
ROLES = ("normal", "fast", "soft", "emphasized", "recent_best")
DB_PATH = str(ROOT / "baby_state.db")


class _Tee:
    def __init__(self, s, f):
        self._s, self._f = s, f

    def write(self, d):
        self._s.write(d)
        self._f.write(d.replace("\r", "\n"))
        self._f.flush()

    def flush(self):
        self._s.flush()
        self._f.flush()


def _record(seconds: float):
    import numpy as np
    import sounddevice as sd
    frames = []
    raw_peak = 0.0
    peak_rms = 0.0

    def cb(indata, n, t, status):
        nonlocal raw_peak, peak_rms
        if n:
            raw_peak = max(raw_peak, float(np.max(np.abs(indata[:, 0]))))   # pre-gain (true mic level)
        g = np.clip(indata[:, 0] * GAIN, -1.0, 1.0)
        frames.append(g.copy())
        e = float(np.sqrt(np.mean(g * g)))
        peak_rms = max(peak_rms, e)                                          # loudest frame this clip
        bar = "#" * min(20, int(e / (THRESHOLD * 2) * 20))
        print(f"\r   level [{bar:<20}] {e:.4f}", end="", flush=True)

    with sd.InputStream(samplerate=SR, channels=1, dtype="float32", callback=cb):
        sd.sleep(int(seconds * 1000))
    # Final line shows the PEAK, not the trailing silence: \r overwrites the meter every chunk, and
    # the last frames of the fixed window are silence, so the meter would otherwise be stuck at
    # ~0.0001 with an empty bar — looking like nothing was captured even when speech came mid-clip.
    peak_bar = "#" * min(20, int(peak_rms / (THRESHOLD * 2) * 20))
    print(f"\r   level [{peak_bar:<20}] {peak_rms:.4f}  (peak)")
    audio = np.concatenate(frames).astype("float32") if frames else np.zeros(1, "float32")
    return audio, raw_peak


def _analyze(audio):
    """Trim the speech run with a RELATIVE threshold (scale-invariant, Rule 10); return
    (segment|None, peak, dur, reasons). 2B: boundary = max(ABS_FLOOR, REL_K*peak) so faint vowels keep
    their body instead of collapsing to the loud core. 2C: relaxed 300ms gap + an anti-chop floor that
    widens to the full voiced span if the first run came out implausibly short (the I:slow 0.19s case)."""
    import numpy as np
    raw_peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    thr = max(ABS_FLOOR, REL_K * raw_peak)                      # 2B: relative, with a silence floor
    mask = np.abs(audio) > thr
    if not mask.any():
        return None, raw_peak, 0.0, [f"silence (peak {raw_peak:.4f} < threshold {thr:.4f})"]
    start = int(np.argmax(mask))
    end, gap, gap_limit, k = start, 0, int(GAP_S * SR), start   # 2C: relaxed gap (300ms)
    while k < len(audio):
        if abs(audio[k]) > thr:
            end, gap = k, 0
        else:
            gap += 1
            if gap > gap_limit:
                break
        k += 1
    a = max(0, start - int(0.05 * SR))
    b = min(len(audio), end + int(0.05 * SR))
    seg = audio[a:b][: int(MAX_SPEECH_S * SR)]
    if len(seg) / SR < MIN_RETAINED_S:                          # 2C anti-chop: run too short -> widen
        idx = np.flatnonzero(mask)                              # to the FULL voiced span (first..last)
        a2 = max(0, int(idx[0]) - int(0.05 * SR))
        b2 = min(len(audio), int(idx[-1]) + int(0.05 * SR))
        seg = audio[a2:b2][: int(MAX_SPEECH_S * SR)]
    dur = len(seg) / SR
    peak = float(np.max(np.abs(seg)))
    reasons = []
    if dur < MIN_SPEECH_S:
        reasons.append(f"duration too short ({dur:.2f}s < {MIN_SPEECH_S}s)")
    if peak < THRESHOLD:
        reasons.append(f"peak too low ({peak:.4f} < {THRESHOLD})")
    return (None, peak, dur, reasons) if reasons else (seg, peak, dur, [])


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    from core.dto import AcousticTemplateDTO, TokenMasteryDTO, UtteranceDTO
    from core.enums import FeatureType
    from infrastructure.acoustic import MfccDtwMatcher
    from infrastructure.clock import SystemClock
    from storage.connection import SqliteDatabase
    from storage.repositories import AcousticMemoryRepo, TokenMasteryRepo

    letters = [a.upper() for a in (sys.argv[1:] or ["A", "B", "C"])]
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    fh = open(logs / f"enroll-{ts}.log", "w", encoding="utf-8")
    sys.stdout = _Tee(sys.stdout, fh)

    clock = SystemClock()
    db = SqliteDatabase(DB_PATH)
    conn = db.writer_connection()
    tokens = TokenMasteryRepo(conn)
    acoustic = AcousticMemoryRepo(conn)
    matcher = MfccDtwMatcher()

    print("=========================================")
    print(" Nexa letter enrollment")
    print(f" Letters: {' '.join(letters)}   ({SAMPLES_PER_LETTER} samples each)")
    print(" Follow the prompts. Speak ONLY the letter, clearly and consistently.")
    print("=========================================\n")

    enrolled: dict[str, list[bytes]] = {}
    spreads: dict[str, float] = {}

    for letter in letters:
        tok = letter.lower()
        if tokens.get(tok) is None:
            tokens.upsert(TokenMasteryDTO(tok, 0.0, 0, 0, 0.3, clock.now_ms()))
        conn.execute("DELETE FROM acoustic_memory WHERE token_id=?", (tok,))   # fresh templates
        conn.commit()
        samples: list[tuple[float, float, bytes]] = []
        while len(samples) < SAMPLES_PER_LETTER:
            n = len(samples) + 1
            print(f"=== Enrolling letter {letter}  (sample {n}/{SAMPLES_PER_LETTER}) ===")
            print(f"Speak:  {letter}")
            input(f'> Press Enter when ready, then say "{letter}" clearly... ')
            print("Recording... speak now!")
            audio, raw_peak = _record(RECORD_SECONDS)
            seg, peak, dur, reasons = _analyze(audio)
            if seg is None:
                print(f"Rejected sample {n}/{SAMPLES_PER_LETTER}.  Quality: TOO QUIET/SHORT")
                print(f"   raw peak {raw_peak:.4f} (gained {peak:.4f})")
                for r in reasons:
                    print(f"   - {r}")
                input("> Press Enter to redo this sample... ")
                print()
                continue
            pcm = (seg * 32768.0).astype("int16").tobytes()
            blob = matcher.extract_features(
                UtteranceDTO(uuid.uuid4().hex, pcm, SR, 0, int(dur * 1000), int(dur * 1000)))
            acoustic.upsert_bounded(
                AcousticTemplateDTO(uuid.uuid4().hex, tok, FeatureType.MFCC, _featver(),
                                    blob, peak, ROLES[len(samples) % len(ROLES)], clock.now_ms()),
                SAMPLES_PER_LETTER)
            conn.commit()
            samples.append((peak, dur, blob))
            print(f"Captured.  Quality: GOOD  (raw peak {raw_peak:.4f}, gained {peak:.4f}, {dur:.2f}s).  "
                  f"Saved sample {n}/{SAMPLES_PER_LETTER}.")
            _print_preview(letter, blob, enrolled, matcher)        # what would Nexa recognize this as?
            enrolled.setdefault(letter, []).append(blob)
            if len(samples) < SAMPLES_PER_LETTER:
                input("> Press Enter for next sample... ")
            print()

        spreads[letter] = _letter_summary(letter, samples, matcher)
        print()

    _final_summary(enrolled, spreads, matcher)
    db.close()


def _featver() -> int:
    from infrastructure.acoustic import _FEATURE_VERSION
    return _FEATURE_VERSION


def _print_preview(target, blob, enrolled, matcher) -> None:
    """Per-attempt recognition: which letter does this sample match, vs all enrolled so far."""
    scores = []
    for letter, blobs in enrolled.items():
        if blobs:
            scores.append((letter, min(matcher.distance(blob, b) for b in blobs)))
    scores.sort(key=lambda x: x[1])
    if not scores:
        print("  Nexa heard (preview): (first template -- nothing to compare against yet)")
        return
    n_self = len(enrolled.get(target, []))
    if n_self == 0:
        print(f"  Nexa heard (preview): (first {target} sample -- baseline, no {target} to compare yet)")
    else:
        winner = scores[0][0]
        if winner == target:
            print(f"  Nexa heard (preview): {winner}   (matches target)")
        else:
            prov = f"  [provisional: only {n_self} {target} sample(s) so far]" if n_self < 3 else ""
            print(f"  Nexa heard (preview): {winner}   (!! heard {winner}, not {target}){prov}")
    print("  Top matches:")
    for letter, dist in scores[:4]:
        print(f"    {letter} -> distance {dist:.1f}")


def _letter_summary(letter, samples, matcher) -> float:
    peaks = [s[0] for s in samples]
    durs = [s[1] for s in samples]
    blobs = [s[2] for s in samples]
    n = len(blobs)
    centrality = []
    for i in range(n):
        ds = [matcher.distance(blobs[i], blobs[j]) for j in range(n) if j != i]
        centrality.append(sum(ds) / len(ds) if ds else 0.0)
    spread = sum(centrality) / n if n else 0.0
    best = centrality.index(min(centrality)) + 1
    worst = centrality.index(max(centrality)) + 1
    print(f"Letter {letter} enrollment complete ({n}/{n} saved)")
    print(f"  Average peak:        {sum(peaks)/n:.3f}")
    print(f"  Average duration:    {sum(durs)/n:.2f}s")
    print(f"  Template consistency (avg DTW spread): {spread:.1f}   (lower = more consistent)")
    print(f"  Best template: sample {best}    Worst template: sample {worst}")
    return spread


def _final_summary(enrolled, spreads, matcher) -> None:
    print("=========================================")
    counts = ", ".join(f"{L}({len(b)})" for L, b in enrolled.items())
    print(f"All done!  Enrolled: {counts}")
    print("Templates saved to baby_state.db.")
    print("\nTemplate quality (DTW spread per letter, lower = more consistent):")
    for L, sp in spreads.items():
        print(f"  {L}: {sp:.1f}")
    # leave-one-out separability — does each sample's nearest neighbor share its letter?
    allt = [(L, b) for L, blobs in enrolled.items() for b in blobs]
    correct = 0
    for i, (li, bi) in enumerate(allt):
        bd, bl = float("inf"), None
        for j, (lj, bj) in enumerate(allt):
            if i == j:
                continue
            d = matcher.distance(bi, bj)
            if d < bd:
                bd, bl = d, lj
        correct += (bl == li)
    acc = correct / len(allt) if allt else 0.0
    print(f"\nSeparability (leave-one-out): {correct}/{len(allt)} = {acc*100:.0f}%")
    if acc >= 0.8:
        print("Verdict: GOOD -- recognition should work well.")
    elif acc >= 0.6:
        print("Verdict: MARGINAL -- some letters may confuse; corrections will help.")
    else:
        print("Verdict: POOR -- letters are confusable; re-enroll more consistently or pick more")
        print("         distinct letters first (e.g. A, M, O). I'll read this and advise.")
    print("=========================================")
    print("You can close this window.")


if __name__ == "__main__":
    main()
