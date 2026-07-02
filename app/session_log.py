"""One session log file (E: only) that captures EVERYTHING the app prints.

A Tee mirrors stdout into the log file, so every console line — banner, mic meter, captured
text, baby replies, capture durations, errors — lands in the single log automatically.
"""
from __future__ import annotations

import datetime
import pathlib

LOGS_DIR = pathlib.Path(__file__).resolve().parents[1] / "logs"


class Tee:
    def __init__(self, stream, file_handle):
        self._s = stream
        self._f = file_handle

    def write(self, data):
        self._s.write(data)
        self._f.write(data.replace("\r", "\n"))   # \r meter updates become lines in the log
        self._f.flush()

    def flush(self):
        self._s.flush()
        self._f.flush()


def open_session_log():
    LOGS_DIR.mkdir(exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = LOGS_DIR / f"session-{ts}.log"
    fh = open(path, "w", encoding="utf-8")
    fh.write(f"=== Nexa session {ts} ===\n")
    fh.flush()
    return path, fh
