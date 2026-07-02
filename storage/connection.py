"""SQLite connection management (IDatabase — Rule 59, RGS §23, HLD §16).

Per-thread connections: sqlite3 connections are thread-affine (check_same_thread), so each
thread that touches the DB gets its OWN connection (thread-local). WAL mode + busy_timeout let
these connections read/write the same file concurrently (single-writer semantics preserved by
the DBWriter being the only writer thread). Repos/DBWriter are given `connection` (a callable)
so they resolve the calling thread's connection on each use. sqlite3 imported here only (Rule I1).
"""
from __future__ import annotations

import pathlib
import sqlite3
import threading
from typing import Any

_SCHEMA_PATH = pathlib.Path(__file__).resolve().parent / "schema.sql"


class SqliteDatabase:
    """IDatabase implementation with per-thread connections."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._local = threading.local()
        self._all: list[sqlite3.Connection] = []
        self._lock = threading.Lock()
        self._init_schema()

    # ── pragmas / schema ────────────────────────────────────────────────────
    def _apply_pragmas(self, conn: sqlite3.Connection) -> None:
        conn.execute("PRAGMA journal_mode=WAL")        # RGS §23 — concurrent readers + 1 writer
        conn.execute("PRAGMA busy_timeout=3000")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")

    def _new_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        self._apply_pragmas(conn)
        return conn

    def _init_schema(self) -> None:
        conn = self._new_connection()
        try:
            conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
            conn.commit()
        finally:
            conn.close()

    # ── IDatabase ───────────────────────────────────────────────────────────
    def connection(self) -> Any:
        """The calling thread's own connection (created on first use in that thread)."""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._new_connection()
            self._local.conn = conn
            with self._lock:
                self._all.append(conn)
        return conn

    # writer/readonly both resolve to the per-thread connection (WAL handles concurrency)
    def writer_connection(self) -> Any:
        return self.connection()

    def readonly_connection(self) -> Any:
        return self.connection()

    def close(self) -> None:
        with self._lock:
            for conn in self._all:
                try:
                    conn.close()
                except Exception:
                    pass
            self._all.clear()
        self._local = threading.local()
