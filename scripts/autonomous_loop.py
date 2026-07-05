#!/usr/bin/env python
r"""AUTONOMOUS LOOP v0 — the smallest complete digital-child loop (Path A milestone).

Per turn (continuous listening; no press-to-record):
    you speak (auto-detected via VAD)
      -> 2B/2C _analyze trim                     Rule 14 contract (reuse READ-ONLY) — the F012 fix, live
      -> recognize                              FROZEN recognizer (read-only), use_cmn=False (vowel parity)
      -> Nexa SPEAKS her guess (SAPI TTS):
           CONFIDENT  -> "A."
           UNCERTAIN  -> "I think that was A."
           REJECT     -> "Hmm, I didn't catch that. Say it again?"
      -> "> What did you actually say? type it:"  <- VERIFICATION (the only way to know she was right)
      -> RESULT: MATCH / MISMATCH ; on mismatch Nexa says "Got it. You said E."
      -> log (heard vs truth) -> logs/loop-recognitions-<ts>.log  (NO DB, NO learning yet)

TTS: Windows SAPI `SpVoice.Speak` DIRECTLY (synchronous, repeatable). pyttsx3's reused engine hangs on the
2nd `runAndWait()` (Windows SAPI bug) — that froze the first run. Graceful text-only fallback.

ISOLATION (Rules 11/13/14): reuses the FROZEN recognizer + `_analyze` trim + SoundDeviceInput +
MicPerceptionSource READ-ONLY. Writes to NO frozen file/DB. Threads = the PortAudio mic callback (T2) +
this main loop only; NO DB threads -> old cross-thread-DB crash path absent. Mic SUSPENDED during speech +
frame queue drained (no self-hearing). Type 'quit' to stop.
"""
from __future__ import annotations

import datetime
import pathlib
import sys
import time
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from config import AudioConfig  # noqa: E402
from core.domain.recognition import DEFAULT_REJECT_DISTANCE, recognize  # noqa: E402
from core.dto import UtteranceDTO  # noqa: E402
from infrastructure.acoustic import MfccDtwMatcher  # noqa: E402
from modules.audio_engine import MicPerceptionSource  # noqa: E402

CFG = AudioConfig()
DB_PATH = str(ROOT / "baby_state.db")
NEAR_REJECT = DEFAULT_REJECT_DISTANCE - 3.0   # accepted but within 3 of the reject cliff => uncertain


class _RawPerception:
    """MicPerceptionSource.poll() calls perception.process(utt); we want the raw utterance back."""

    def process(self, utt):
        return utt


def decide_state(result, near_reject: float = NEAR_REJECT) -> str:
    """3-state confidence from a RecognitionResult (pure)."""
    if result is None or not result.accepted or result.best_token is None:
        return "REJECT"
    if result.close_call or result.best_distance >= near_reject:
        return "UNCERTAIN"
    return "CONFIDENT"


def response_text(state: str, letter: str) -> str:
    """What Nexa SAYS for each state (pure)."""
    if state == "CONFIDENT":
        return f"{letter}."
    if state == "UNCERTAIN":
        return f"I think that was {letter}."
    return "Hmm, I didn't catch that. Say it again?"


def correction_ack(truth: str) -> str:
    return f"Got it. You said {truth.upper()}."


def _make_say():
    """Return a blocking say(text). Windows SAPI SpVoice.Speak directly (synchronous + repeatable);
    pyttsx3's reused engine hangs on the 2nd runAndWait. Falls back to text-only if SAPI is unavailable."""
    try:
        import comtypes.client  # pyttsx3 already pulls this in on Windows
        voice = comtypes.client.CreateObject("SAPI.SpVoice")

        def say(text: str) -> None:
            try:
                voice.Speak(text)
            except Exception as e:
                print(f"  (tts error: {e})")
        return say
    except Exception as e:
        print(f"  (SAPI unavailable: {e}; running text-only)")
        return lambda text: None


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    from enroll_letters import SR, _Tee, _analyze
    from infrastructure.audio_io import SoundDeviceInput
    from infrastructure.clock import SystemClock
    from infrastructure.queues import BoundedQueue
    from storage.connection import SqliteDatabase
    from storage.repositories import AcousticMemoryRepo

    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    fh = open(logs / f"loop-{ts}.log", "w", encoding="utf-8")
    sys.stdout = _Tee(sys.stdout, fh)
    rec = open(logs / f"loop-recognitions-{ts}.log", "w", encoding="utf-8")
    rec.write("n\theard\tstate\tdist\tmargin\tpeak\ttruth\tcorrect\n")

    learn = "--learn" in sys.argv                       # v1: golden-gated continual learning (G1-G5)
    db_path = DB_PATH
    if learn:
        from loop_learning import ensure_learn_db
        db_path = ensure_learn_db(ROOT)                 # G1: learn-DB copy; frozen baby_state.db untouched
        print(f" [learning ON - memory: {pathlib.Path(db_path).name}; frozen DB untouched]")

    clock = SystemClock()
    audio_in = SoundDeviceInput(clock, sample_rate=CFG.sample_rate, frame_ms=CFG.frame_ms,
                                energy_threshold=CFG.vad_energy_threshold, input_gain=CFG.input_gain)
    frame_queue = BoundedQueue(128, drop_oldest=True)
    mic = MicPerceptionSource(audio_in=audio_in, perception=_RawPerception(), clock=clock,
                              frame_queue=frame_queue, cfg=CFG, end_silence_ms=CFG.end_silence_ms,
                              min_speech_ms=CFG.vad_min_speech_ms, preroll_ms=CFG.preroll_ms,
                              frame_ms=CFG.frame_ms)
    say = _make_say()
    matcher = MfccDtwMatcher(use_cmn=False)   # vowel parity with the frozen recognizer

    db = SqliteDatabase(db_path)
    conn = db.connection()
    acoustic = AcousticMemoryRepo(db.connection)
    enrolled = {tok: [t.vector_blob for t in acoustic.list_for_token(tok)]
                for (tok,) in conn.execute("SELECT DISTINCT token_id FROM acoustic_memory").fetchall()}
    if not enrolled:
        print(" No enrolled templates found.")
        db.close()
        return
    candidates: list[dict] = []                          # v1 learning candidates (consolidated at quit)

    def speak(text: str) -> None:
        """Suspend mic -> speak (blocks to completion) -> resume -> drain frames captured around speech."""
        print(f'  Nexa: "{text}"')
        audio_in.suspend()
        say(text)
        audio_in.resume()
        while frame_queue.get(timeout_ms=0) is not None:   # discard anything captured during/around speech
            pass

    print("=========================================")
    print(" Nexa - AUTONOMOUS LOOP v0  (say a vowel; I answer out loud, then you type what you said)")
    print(f" Enrolled: {' '.join(sorted(k.upper() for k in enrolled))}")
    print(" Speak a vowel -> I answer -> type the letter you ACTUALLY said (so we can verify). 'quit' to stop.")
    print("=========================================\n")

    from infrastructure.acoustic import _FEAT_DIM
    dbg = logs / f"loop-debug-{ts}"                     # confident-wrong dumps (features only, Rule 30)
    lat_ms: list[float] = []                            # compute latency: poll-return -> about to speak
    by_state = {"CONFIDENT": [0, 0], "UNCERTAIN": [0, 0], "REJECT": [0, 0]}   # [correct, total]
    conf_wrong = 0

    mic.start()
    n = matched = 0
    try:
        speak("Hi, I'm Nexa. Say a letter.")
        while True:
            while frame_queue.get(timeout_ms=0) is not None:   # drain typing/ambient before listening again
                pass
            utt = mic.poll(timeout_ms=None)                    # wait (continuous) for the next utterance
            if utt is None:
                continue
            t_cap = time.perf_counter()                        # capture done (incl. the ~350ms VAD tail)
            vad = np.frombuffer(utt.pcm, dtype="int16").astype("float32") / 32768.0
            raw_peak = float(np.max(np.abs(vad))) if vad.size else 0.0
            seg, peak, dur, reasons = _analyze(vad)            # Rule 14 trim (the F012 contract)
            feats = None
            if seg is None:
                result, state, letter, dist, margin = None, "REJECT", "?", -1.0, -1.0
            else:
                pcm = (np.asarray(seg, dtype="float32") * 32768.0).astype("int16").tobytes()
                feats = matcher.extract_features(UtteranceDTO(uuid.uuid4().hex, pcm, SR, 0, int(dur * 1000), int(dur * 1000)))
                result = recognize(feats, enrolled, matcher)
                state = decide_state(result)
                letter = (result.best_token or "?").upper()
                dist = result.best_distance
                margin = result.margin if result.margin != float("inf") else -1.0
            lat_ms.append((time.perf_counter() - t_cap) * 1000.0)   # trim+recognize compute latency (ms)
            print(f"  [heard {letter} | {state} | dist {dist:.1f} | margin {margin:.1f} | peak {raw_peak:.3f}]")
            speak(response_text(state, letter))

            typed = input("> What did you actually say? type it: ").strip().lower()
            if typed in ("quit", "q", "exit"):
                break
            if not typed:
                print("  (nothing typed - skipped, not counted)\n")
                continue
            truth = typed
            correct = bool(result is not None and result.accepted and result.best_token == truth)
            n += 1
            matched += 1 if correct else 0
            by_state[state][1] += 1
            by_state[state][0] += 1 if correct else 0
            if correct:
                print("RESULT: MATCH")
            else:
                print(f"RESULT: MISMATCH  (Nexa heard {letter}, you said {truth.upper()!r})")
                speak(correction_ack(truth))
                if learn:                                          # v1: collect candidate (gated at quit, G2/G4)
                    from loop_learning import eligible
                    ok, reason = eligible(state, margin, truth, enrolled, feats is not None)
                    print(f"  (learning candidate: {'YES - ' + reason if ok else 'no - ' + reason})")
                    if ok:
                        candidates.append({"n": n, "truth": truth, "blob": feats, "reason": reason,
                                           "state": state, "margin": margin})
                if feats is not None and result is not None:      # F014: dump EVERY mismatch capture (hardset material)
                    dbg.mkdir(exist_ok=True)
                    top = " | ".join(f"{t.upper()} {d:.1f}" for t, d in result.scores[:4])
                    with open(dbg / "wrongs.log", "a", encoding="utf-8") as f:
                        f.write(f"n={n} state={state} heard={letter} said={truth.upper()} dist={dist:.1f} margin={margin:.1f} peak={raw_peak:.4f} | {top}\n")
                    np.save(dbg / f"wrong_{n}_{truth}_{letter.lower()}.npy",
                            np.frombuffer(feats, dtype="float32").reshape(-1, _FEAT_DIM))
                if state == "CONFIDENT" and result is not None:   # the DANGEROUS case (could poison learning) -> count it
                    conf_wrong += 1
            rec.write(f"{n}\t{letter}\t{state}\t{dist:.1f}\t{margin:.1f}\t{raw_peak:.4f}\t{truth.upper()}\t{int(correct)}\n")
            rec.flush()
            print(f"  running {matched}/{n}\n")
    except KeyboardInterrupt:
        print("\n (interrupted)")
    finally:
        audio_in.stop()                                  # stop listening BEFORE the (long) consolidation
        if learn:
            print("\n----- sleep learning (golden-gated consolidation, G3/G5/G6) -----")
            try:
                say("Let me think about what you taught me.")
                from eval_golden import evaluate, weighted
                from infrastructure.clock import SystemClock
                from loop_learning import consolidate, make_commit, score_hardset
                hard_dir = ROOT / "eval" / "hard_v1"
                hs_before = score_hardset(hard_dir, enrolled, matcher)      # F014 usefulness measure
                commit = make_commit(conn, acoustic, SystemClock().now_ms)

                def _tokens():
                    return [r[0] for r in conn.execute(
                        "SELECT DISTINCT token_id FROM acoustic_memory").fetchall()]

                def meta_fn():                     # (tid, role, blob) per token -> EXACT commit simulation (F017)
                    return {tok: [(t.template_id, t.role, t.vector_blob) for t in acoustic.list_for_token(tok)]
                            for tok in _tokens()}

                def loads_fn(truth, correct_ids):  # C3: hardset wins per learned template (eviction policy)
                    from loop_learning import learned_loads
                    tpls = [(t.template_id, t.role, t.vector_blob) for t in acoustic.list_for_token(truth)]
                    return learned_loads(hard_dir, truth, tpls, matcher, correct_ids)

                def db_reload_fn():                # ground-truth pool re-read after each commit (F017)
                    return {tok: [t.vector_blob for t in acoustic.list_for_token(tok)] for tok in _tokens()}

                def hard_fn(pool):                 # G6: PER-CLIP 0-regression guard inside the gate
                    return {cid: ok for cid, truth, heard, ok
                            in score_hardset(hard_dir, pool, matcher)["details"]}

                results = consolidate(candidates, enrolled, matcher, evaluate, weighted, commit,
                                      meta_fn=meta_fn, hard_fn=hard_fn, db_reload_fn=db_reload_fn,
                                      loads_fn=loads_fn)
                enrolled_after = db_reload_fn()
                hs_after = score_hardset(hard_dir, enrolled_after, matcher)
                from loop_learning import promote_failures                     # F018: SYMMETRIC hardset
                kept_turns = {r["n"] for r in results if r["keep"]}
                promote_failures(dbg, hard_dir, kept_turns, ts)                # every session, both classes
                if hs_before["n"]:
                    print(f" HARDSET (live-failure eval, G6-gated non-decrease): {hs_before['correct']}/{hs_before['n']}"
                          f" -> {hs_after['correct']}/{hs_after['n']}")
                    for cid, truth, heard, ok in hs_after["details"]:
                        print(f"   {cid}: truth {truth.upper()} heard {heard.upper()} {'OK' if ok else 'WRONG'}")
                with open(logs / f"loop-learned-{ts}.log", "w", encoding="utf-8") as lf:   # provenance (G5)
                    lf.write("turn\ttruth\tstate\tmargin\treason\tkept\tfixed\tregressed\n")
                    for r in results:
                        lf.write(f"{r['n']}\t{r['truth'].upper()}\t{r['state']}\t{r['margin']:.1f}\t"
                                 f"{r['reason']}\t{int(r['keep'])}\t{r['fixed']}\t{r['regressed']}\n")
                kept = sum(1 for r in results if r["keep"])
                say(f"I learned {kept} new thing{'s' if kept != 1 else ''}." if kept else "Nothing new to remember.")
            except Exception as e:
                print(f" (learning consolidation error: {e})")
        try:
            say("Bye bye.")
        except Exception:
            pass
        print("\n=========================================")
        print(f" session: {matched}/{n} verified-correct" + (f" = {100 * matched / n:.1f}%" if n else ""))
        for st in ("CONFIDENT", "UNCERTAIN", "REJECT"):
            c, t = by_state[st]
            if t:
                print(f"   {st:10} {c}/{t} = {100 * c / t:.0f}%")
        print(f"   CONFIDENT-WRONG (dangerous for learning): {conf_wrong}"
              + (f"  -> logs/{dbg.name}/wrongs.log" if conf_wrong else ""))
        if lat_ms:
            s = sorted(lat_ms)
            p95 = s[min(len(s) - 1, int(0.95 * (len(s) - 1)))]
            print(f"   compute latency (trim+recognize): median {s[len(s) // 2]:.0f}ms  p95 {p95:.0f}ms  max {s[-1]:.0f}ms")
            print(f"   (+ ~{CFG.end_silence_ms}ms VAD end-silence tail + TTS startup = rest of perceived latency)")
        print("=========================================")
        print(f" logs: loop-{ts}.log + loop-recognitions-{ts}.log")
        rec.close()
        db.close()


if __name__ == "__main__":
    main()
