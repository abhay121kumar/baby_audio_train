"""Rule I1 enforcement — no vendor/hardware imports in core/ or modules/.

This is an architecture-drift guard (TS Gate 4 / Rule T23): the build fails if anyone
imports a concrete engine outside infrastructure/ or app/.
"""
import pathlib
import re

# Vendor/hardware/OS-binding libs that must NOT appear in core/ or modules/ (Rule T9/I1).
FORBIDDEN_TOP_LEVEL = {
    "sounddevice",
    "whisper",
    "faster_whisper",
    "sqlite3",
    "pyttsx3",
    "piper",
    "psutil",
    "numpy",      # DSP/feature math belongs in infrastructure/acoustic, not core
}

GUARDED_ROOTS = ("core", "modules")
_IMPORT_RE = re.compile(r"^\s*(?:import|from)\s+([a-zA-Z0-9_.]+)")

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _violations() -> list[str]:
    found: list[str] = []
    for root in GUARDED_ROOTS:
        for py in (PROJECT_ROOT / root).rglob("*.py"):
            for lineno, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1):
                m = _IMPORT_RE.match(line)
                if not m:
                    continue
                top = m.group(1).split(".")[0]
                if top in FORBIDDEN_TOP_LEVEL:
                    rel = py.relative_to(PROJECT_ROOT)
                    found.append(f"{rel}:{lineno}: {line.strip()}")
    return found


def test_no_vendor_imports_in_core_and_modules():
    violations = _violations()
    assert not violations, "Rule I1 violations:\n" + "\n".join(violations)


# ── Rule I3 — internal import-graph direction ────────────────────────────────
# Allowed internal dependencies per package (self always allowed).
ALLOWED_EDGES: dict[str, set[str]] = {
    "config": set(),
    "core": {"config"},
    "modules": {"core", "config"},
    "infrastructure": {"core", "config"},
    "storage": {"core", "config"},
    "app": {"core", "modules", "infrastructure", "storage", "config"},
}
INTERNAL_PACKAGES = set(ALLOWED_EDGES)


def _graph_violations() -> list[str]:
    found: list[str] = []
    for pkg, allowed in ALLOWED_EDGES.items():
        pkg_dir = PROJECT_ROOT / pkg
        if not pkg_dir.exists():
            continue
        for py in pkg_dir.rglob("*.py"):
            for lineno, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1):
                m = _IMPORT_RE.match(line)
                if not m:
                    continue
                top = m.group(1).split(".")[0]
                if top in INTERNAL_PACKAGES and top != pkg and top not in allowed:
                    rel = py.relative_to(PROJECT_ROOT)
                    found.append(f"{rel}:{lineno}: forbidden '{pkg} -> {top}': {line.strip()}")
    return found


def test_internal_import_graph_direction():
    violations = _graph_violations()
    assert not violations, "Rule I3 violations:\n" + "\n".join(violations)
