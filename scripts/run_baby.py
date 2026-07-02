r"""Real Nexa (PRODUCTION) — the guided letter-recognition flow the user runs via run_baby.ps1.

This is the PRODUCTION consumer (Rule 8). It is intentionally the SAME guided format + asking as
Claude's validation consumer scripts/recognize_letters.py:

    === Recognizing letter A  (attempt 1/3) ===
    Speak:  A
    > Press Enter when ready, then say "A" clearly...
    Recording... speak now!
       level [        ] 0.0001
    Captured.  Quality: GOOD  (raw peak ..., gained ..., ...s).
      Nexa heard: A
      Top matches:
        A -> distance 10.3
    > What did you actually say? type it: a
    RESULT: MATCH

Both consumers share ONE producer (core.domain.recognition.recognize) and ONE capture pipeline
(enroll_letters._record/_analyze) so they behave identically. They differ ONLY in being separate
processes with separate logs: this one writes logs/session-<ts>.log; the test writes recognize-<ts>.log.
NOTE: keep this loop in sync with recognize_letters.py (the user forbids editing the test file).
Standalone (no session threads -> no cross-thread DB).
"""
from __future__ import annotations

import datetime
import pathlib
import re
import sys
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from enroll_letters import RECORD_SECONDS, SR, _Tee, _analyze, _record  # noqa: E402

from core.domain.recognition import recognize  # noqa: E402 -- the shared PRODUCER (Rule 8)

DB_PATH = str(ROOT / "baby_state.db")
ATTEMPTS_PER_LETTER = 3   # repeat each letter N times (catches slang / pronunciation variation)
# Reject/close-call thresholds live in core.domain.recognition (single source for both consumers).


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").strip().lower())


def _ask_typed(prompt: str, retries: int = 3) -> str:
    """Ask the user to type their answer; re-prompt on accidental blank Enter (up to `retries`)."""
    for i in range(retries):
        t = input(prompt).strip()
        if t:
            return t
        if i < retries - 1:
            print(f"  (nothing typed -- please type the letter you said. {retries - 1 - i} tr{'y' if retries - 1 - i == 1 else 'ies'} left)")
    return ""


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    from core.dto import UtteranceDTO
    from infrastructure.acoustic import MfccDtwMatcher
    from storage.connection import SqliteDatabase
    from storage.repositories import AcousticMemoryRepo

    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    fh = open(logs / f"session-{ts}.log", "w", encoding="utf-8")
    sys.stdout = _Tee(sys.stdout, fh)

    db = SqliteDatabase(DB_PATH)
    conn = db.connection()
    acoustic = AcousticMemoryRepo(db.connection)
    matcher = MfccDtwMatcher(use_cmn=False)  # sustained-vowel stage only; words/sentences keep CMN (default ON)

    enrolled: dict[str, list[bytes]] = {}
    for row in conn.execute("SELECT DISTINCT token_id FROM acoustic_memory").fetchall():
        tok = row[0]
        enrolled[tok] = [t.vector_blob for t in acoustic.list_for_token(tok)]

    available = sorted(k.upper() for k in enrolled)
    letters = [a.upper() for a in sys.argv[1:]] or available

    print("=========================================")
    print(" Nexa letter recognition")
    if not enrolled:
        print(" No enrolled letters found. Run enrollment first (run_enroll.ps1).")
        print("=========================================")
        db.close()
        return
    print(f" Enrolled: {' '.join(available)}")
    print(" Follow the prompts. Speak ONLY the letter, clearly and consistently.")
    print("=========================================\n")

    matched = total = 0
    per_letter: list[tuple[str, int, int, list[str]]] = []
    for li, letter in enumerate(letters):
        l_match = l_total = 0
        heard_list: list[str] = []
        attempt = 0
        while attempt < ATTEMPTS_PER_LETTER:
            attempt += 1
            print(f"=== Recognizing letter {letter}  (attempt {attempt}/{ATTEMPTS_PER_LETTER}) ===")
            print(f"Speak:  {letter}")
            input(f'> Press Enter when ready, then say "{letter}" clearly... ')
            print("Recording... speak now!")
            audio, raw_peak = _record(RECORD_SECONDS)
            seg, peak, dur, reasons = _analyze(audio)
            if seg is None:
                print("Rejected (does not count).  Quality: TOO QUIET/SHORT")
                print(f"   raw peak {raw_peak:.4f} (gained {peak:.4f})")
                for r in reasons:
                    print(f"   - {r}")
                input("> Press Enter to redo this attempt... ")
                print()
                attempt -= 1                       # a bad capture doesn't burn an attempt
                continue

            pcm = (seg * 32768.0).astype("int16").tobytes()
            blob = matcher.extract_features(
                UtteranceDTO(uuid.uuid4().hex, pcm, SR, 0, int(dur * 1000), int(dur * 1000)))
            result = recognize(blob, enrolled, matcher)        # the shared PRODUCER (Rule 8)
            scores = result.scores
            winner = result.best_token.upper()
            best = result.best_distance
            margin = result.margin

            print(f"Captured.  Quality: GOOD  (raw peak {raw_peak:.4f}, gained {peak:.4f}, {dur:.2f}s).")
            if not result.accepted:
                # too far from EVERY template -> unrecognizable (e.g. clipped/garbled capture); don't guess
                print(f"  Nexa heard: (not sure -- closest is {winner} at {best:.1f}, too far to trust)")
                print("  Top matches:")
                for tok, dist in scores[:4]:
                    print(f"    {tok.upper()} -> distance {dist:.1f}")
                input("> Say it again -- press Enter to redo this attempt... ")
                print()
                attempt -= 1                       # a rejected capture doesn't burn an attempt
                continue
            close = f"   (close call: {winner} vs {scores[1][0].upper()}, margin {margin:.1f})" if result.close_call else ""
            print(f"  Nexa heard: {winner}{close}")
            print("  Top matches:")
            for tok, dist in scores[:4]:
                print(f"    {tok.upper()} -> distance {dist:.1f}")

            typed = _ask_typed("> What did you actually say? type it: ")
            if not typed:
                print("RESULT: SKIPPED  (no answer typed after 3 tries -- not counted)\n")
                if attempt < ATTEMPTS_PER_LETTER:
                    input("> Press Enter for next attempt... ")
                    print()
                continue
            heard_list.append(winner)
            total += 1
            l_total += 1
            if _norm(winner) == _norm(typed):
                matched += 1
                l_match += 1
                print("RESULT: MATCH\n")
            else:
                print(f"RESULT: MISMATCH  (Nexa heard {winner}, you said {typed!r})")
                print("  (not stopping -- I'll read this log and debug)\n")
            if attempt < ATTEMPTS_PER_LETTER:
                input("> Press Enter for next attempt... ")
                print()

        per_letter.append((letter, l_match, l_total, heard_list))
        print(f"Letter {letter}: {l_match}/{l_total} matched   (heard: {', '.join(heard_list) or '-'})")
        if li != len(letters) - 1:
            input("> Press Enter for next letter... ")
        print()

    print("=========================================")
    print(f"Recognition test done.  Matched: {matched}/{total}")
    for letter, lm, lt, hl in per_letter:
        print(f"  {letter}: {lm}/{lt}   (heard: {', '.join(hl) or '-'})")
    print("=========================================")
    print("You can close this window.")
    db.close()


if __name__ == "__main__":
    main()
