#!/usr/bin/env python
r"""STEP 0 - Autonomous capture validation (ISOLATED probe; frozen recognizer reused READ-ONLY).

QUESTION: does the LOCKED v3 vowel recognizer hold accuracy when fed the AUTONOMOUS capture path
(MicPerceptionSource energy-VAD segmentation) instead of the guided _record/_analyze (2B/2C trim)
path it was validated on? (Testing the CAPTURE PIPELINE for the digital child - NOT re-testing vowels;
vowels are just the known test signal.)

ON-SCREEN FORMAT = the CANONICAL BENCHMARK format (train_letters --benchmark): 7 styles per letter
(normal/low/high/quiet/loud/fast/slow), '-> heard X via X:role', confusion matrix, accuracy%, and
capture-peak distribution. We REUSE `train_letters.run_benchmark` VERBATIM (so the format + report are
guaranteed identical) and only inject an AUTONOMOUS capture. The GUIDED (2B/2C) result on the SAME
audio is computed silently -> autocap-cmp-<ts>.log for the paired distance comparison.

ISOLATION (Rule 11/13): reuses READ-ONLY enroll_letters._record/_analyze, MfccDtwMatcher/extract_features
+ core.domain.recognition.recognize, MicPerceptionSource._segment, and train_letters.run_benchmark
(harness, not frozen). Writes to NO frozen file/DB. No brain/CL/response - pure perception.

GATE (user, 2026-07-02): autonomous accuracy >=90% GREEN (proceed) / 80-90% YELLOW (minor seg fix) /
<80% RED (front-end mismatch -> unify capture path or re-enroll under VAD).
"""
from __future__ import annotations

import datetime
import pathlib
import sys
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from config import AudioConfig  # noqa: E402
from core.domain.recognition import recognize  # noqa: E402
from core.dto import AudioFrameDTO, UtteranceDTO  # noqa: E402
from infrastructure.acoustic import MfccDtwMatcher  # noqa: E402
from modules.audio_engine import MicPerceptionSource  # noqa: E402

DB_PATH = str(ROOT / "baby_state.db")
CFG = AudioConfig()


def autonomous_segment(audio, cfg: AudioConfig = CFG):
    """Feed the SAME captured audio through the REAL MicPerceptionSource VAD segmenter, framed exactly
    as SoundDeviceInput does. `audio` is already gain+clipped (from _record) == SoundDeviceInput's
    post-gain samples, so we do NOT re-apply gain. Returns the first emitted UtteranceDTO, or None if
    the VAD never detected speech. Trailing silence is appended so the segmenter closes."""
    src = MicPerceptionSource(audio_in=None, perception=None, clock=None, frame_queue=None, cfg=cfg,
                              end_silence_ms=cfg.end_silence_ms, min_speech_ms=cfg.vad_min_speech_ms,
                              preroll_ms=cfg.preroll_ms, frame_ms=cfg.frame_ms)
    block = int(cfg.sample_rate * cfg.frame_ms / 1000)
    a = np.asarray(audio, dtype="float32")
    tail = np.zeros(int(cfg.sample_rate * (cfg.end_silence_ms / 1000.0 + 0.1)), dtype="float32")
    a = np.concatenate([a, tail])
    for i in range(0, len(a) - block + 1, block):
        fr = np.clip(a[i:i + block], -1.0, 1.0)
        energy = float(np.sqrt(np.mean(fr * fr)))
        pcm = (fr * 32768.0).astype("int16").tobytes()
        frame = AudioFrameDTO(seq=i // block, pcm=pcm, sample_rate=cfg.sample_rate,
                              captured_at_ms=(i // block) * cfg.frame_ms, energy=energy,
                              vad_is_speech=energy >= cfg.vad_energy_threshold)
        utt = src._segment(frame)
        if utt is not None:
            return utt
    return None


def verdict(auto_acc: float) -> str:
    if auto_acc >= 0.90:
        return "GREEN  (>=90%: recognizer transfers through VAD capture -> proceed to autonomous loop)"
    if auto_acc >= 0.80:
        return "YELLOW (80-90%: minor segmentation fix -> port 2B/2C into the live path, or retune VAD)"
    return "RED    (<80%: front-end mismatch -> unify autonomous capture with guided, or re-enroll under VAD)"


def summarize(trials: list) -> dict:
    """Pure: {guided_correct, auto_correct, n, guided_acc, auto_acc, seg_regressions} from counted trials."""
    n = len(trials)
    g = sum(1 for t in trials if t["guided_ok"])
    a = sum(1 for t in trials if t["auto_ok"])
    seg_reg = [t for t in trials if t["guided_ok"] and not t["auto_ok"]]   # guided right, VAD wrong = seg effect
    return {"n": n, "guided_correct": g, "auto_correct": a,
            "guided_acc": (g / n) if n else 0.0, "auto_acc": (a / n) if n else 0.0,
            "seg_regressions": seg_reg}


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    from enroll_letters import RECORD_SECONDS, SR, _Tee, _analyze, _record
    from storage.connection import SqliteDatabase
    from storage.repositories import AcousticMemoryRepo
    from train_letters import STYLE_HINT, benchmark_metrics, run_benchmark   # REUSE the exact 7-style format

    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    fh = open(logs / f"autocap-{ts}.log", "w", encoding="utf-8")
    sys.stdout = _Tee(sys.stdout, fh)
    cmp = open(logs / f"autocap-cmp-{ts}.log", "w", encoding="utf-8")   # SILENT paired guided-vs-auto (my analysis)
    cmp.write("letter\tstyle\tGUIDED_heard\tGUIDED_dist\n")

    db = SqliteDatabase(DB_PATH)
    conn = db.connection()
    acoustic = AcousticMemoryRepo(db.connection)
    matcher = MfccDtwMatcher(use_cmn=False)   # sustained-vowel stage (frozen recognizer parity)

    enrolled: dict[str, list[bytes]] = {}
    for (tok,) in conn.execute("SELECT DISTINCT token_id FROM acoustic_memory").fetchall():
        enrolled[tok] = [t.vector_blob for t in acoustic.list_for_token(tok)]
    if not enrolled:
        print(" No templates found.")
        db.close()
        return
    enrolled_roles = {tok: [(t.role, t.vector_blob) for t in acoustic.list_for_token(tok)] for tok in enrolled}
    letters = [a.lower() for a in sys.argv[1:] if not a.startswith("--")] or sorted(enrolled)

    def feats(seg, dur):
        pcm = (np.asarray(seg, dtype="float32") * 32768.0).astype("int16").tobytes()
        return matcher.extract_features(UtteranceDTO(uuid.uuid4().hex, pcm, SR, 0, int(dur * 1000), int(dur * 1000)))

    def capture(letter, style):
        """SAME prompt lines as train_letters' benchmark capture. Recognition runs on the AUTONOMOUS
        VAD boundary + THE FIX: the guided 2B/2C `_analyze` trim applied to the VAD clip (reuse read-only)
        so its shape matches what the recognizer was validated on. GUIDED (full-window) result -> cmp log."""
        while True:
            print(f"  {letter.upper()} - say it:  {STYLE_HINT[style]}")
            input(f'  > Press Enter, then say "{letter.upper()}"... ')
            print("  Recording... speak now!")
            audio, raw_peak = _record(RECORD_SECONDS)
            seg_g, gpeak, gdur, reasons = _analyze(audio)          # capture-quality gate + GUIDED baseline (full window)
            if seg_g is None:
                print(f"    (didn't catch it: {'; '.join(reasons)} - let's try again)")
                continue
            gres = recognize(feats(seg_g, gdur), enrolled, matcher)   # GUIDED (full window), silent -> cmp log
            cmp.write(f"{letter}\t{style}\t{gres.best_token.upper()}\t{gres.best_distance:.1f}\n")
            cmp.flush()
            utt = autonomous_segment(audio)                        # real MicPerceptionSource VAD boundary
            if utt is None:                                        # VAD found no speech -> recognizer sees raw clip
                return np.asarray(audio, dtype="float32"), raw_peak, len(audio) / SR
            vad = np.frombuffer(utt.pcm, dtype="int16").astype("float32") / 32768.0
            seg_t, tpeak, dur_t, treasons = _analyze(vad)          # THE FIX: guided 2B/2C trim on the VAD clip
            if seg_t is None:                                      # trim found no voiced span -> fall back to raw VAD
                return vad, raw_peak, utt.duration_ms / 1000.0
            return seg_t, raw_peak, dur_t

    debug_dir = logs / f"debug-{ts}"
    print("=========================================")
    print(" Nexa BENCHMARK -- STEP 0 (v2): AUTONOMOUS VAD + 2B/2C TRIM (the fix)")
    print(" (VAD boundary from MicPerceptionSource, then guided _analyze trim; LOCKED recognizer read-only)")
    print(f" Letters: {' '.join(a.upper() for a in letters)}")
    print("=========================================\n")
    trials = run_benchmark(letters, capture=capture, feats=feats, enrolled=enrolled, matcher=matcher,
                           ask_typed=lambda p: input(p).strip(), enrolled_roles=enrolled_roles,
                           debug_dir=debug_dir, dump_all_dir=debug_dir, emit=print)
    m = benchmark_metrics(trials)
    print(f"\n VERDICT (autonomous capture path): {verdict(m['accuracy'])}")
    print(" (paired GUIDED same-audio distances -> autocap-cmp-<ts>.log ; autonomous distances+peaks -> debug-<ts>/all-queries.log)")
    print(" You can close this window.")
    cmp.close()
    db.close()


if __name__ == "__main__":
    main()
