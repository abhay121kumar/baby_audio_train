"""Shared benchmark utilities (timing, RAM sampling, results IO). Stdlib + optional psutil."""
from __future__ import annotations

import json
import pathlib
import time
from contextlib import contextmanager

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
SAMPLES_DIR = PROJECT_ROOT / "tests" / "fixtures" / "audio" / "clean"
RESULTS_DIR = PROJECT_ROOT / "scripts" / "bench" / "results"

TEST_TOKENS = ["A", "E", "ae", "ba", "da", "no", "wrong", "apple", "ball", "cat"]


def now_ms() -> float:
    return time.perf_counter() * 1000.0


@contextmanager
def timed():
    """`with timed() as t: ...; t()` → elapsed ms."""
    start = time.perf_counter()
    elapsed = {}
    yield lambda: (time.perf_counter() - start) * 1000.0


def peak_rss_mb() -> float | None:
    """Current process RSS in MB, or None if psutil is unavailable."""
    try:
        import psutil  # type: ignore
    except ImportError:
        return None
    return psutil.Process().memory_info().rss / (1024 * 1024)


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1)))))
    return s[k]


def write_results(name: str, data: dict) -> pathlib.Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def list_samples() -> list[pathlib.Path]:
    if not SAMPLES_DIR.exists():
        return []
    return sorted(SAMPLES_DIR.glob("*.wav"))


def require(module: str) -> object | None:
    """Import a candidate engine; return None (with a message) if not installed."""
    try:
        return __import__(module)
    except ImportError:
        print(f"[skip] '{module}' not installed in this venv — see scripts/bench/setup_env.ps1")
        return None
