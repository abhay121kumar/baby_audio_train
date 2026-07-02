r"""Entrypoint — bootstrap/wiring only (Rule 26). No business logic.

Usage:
  python -m app.main                 # live: opens mic, Nexa listens, ready to teach
Run via scripts/run_baby.ps1 (sets E: caches + TMP/TEMP -> E:, Rule 1).
Everything printed is mirrored into one E: session log (logs/session-<ts>.log).
"""
from __future__ import annotations

import argparse
import sys
import time


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="Baby AI (Nexa)")
    ap.add_argument("--db", default="E:\\personal_project_2.o\\baby_ai\\baby_state.db")
    ap.add_argument("--stt-model", default="base.en")
    args = ap.parse_args()

    from app.bootstrap import build_live_system
    from app.session_log import Tee, open_session_log

    log_path, fh = open_session_log()
    sys.stdout = Tee(sys.stdout, fh)          # one log file = everything printed (Rule: one log)
    print(f"(session log: {log_path})")
    print("Waking Nexa up (loading her ears and voice)...")

    running = build_live_system(args.db, stt_model=args.stt_model)
    running.log_path = log_path
    running.start()
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nPutting Nexa to sleep... (saving what she learned)")
        running.stop()
        print(f"Good night!  (log: {log_path})")


if __name__ == "__main__":
    main()
