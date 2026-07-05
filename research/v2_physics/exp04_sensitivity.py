#!/usr/bin/env python
r"""V2-physics EXP-04 — SENSITIVITY: WHY does a representation win? (isolated; CHARTER.md). 2026-07-05.

Advisor: accuracy says WHICH wins; sensitivity says WHY. For each nuisance perturbation, measure how far
each representation's vector MOVES (in units of its OWN natural spread -> z-scored, cross-rep comparable).
LOWER = more robust to that nuisance. This is also a GEOMETRY probe: how each nuisance deforms the space.

Perturbations synthesized from the existing trimmed segments (NO new data):
  noise@20dB, noise@10dB (additive gaussian) · clip@0.5 (hard saturation = the live Y-killer) ·
  speed x0.8 / x1.25 (time-stretch) · lowpass (mic/distance muffling).
Rule: only the CURRENT 3 representations (MFCC/Formant/LPC) — no new challengers until the winner is
explained. Reads ONLY eval/v2_raw + frozen primitives READ-ONLY. FAST FOREGROUND (no Monitor/bg/C:)."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research" / "v2_physics"))

import numpy as np  # noqa: E402

from bench import LETTERS, load, rep_formant, rep_lpc, rep_mfcc  # noqa: E402 -- reuse reps (isolated)

SR = 16000
rng = np.random.default_rng(7)
REPS = {"MFCC-24": rep_mfcc, "FORMANT-5": rep_formant, "LPC-8": rep_lpc}


def add_noise(seg, snr_db):
    p_sig = np.mean(seg ** 2) + 1e-12
    p_noise = p_sig / (10 ** (snr_db / 10))
    return seg + rng.normal(0, np.sqrt(p_noise), len(seg))


def clip_sat(seg, frac):
    thr = frac * (np.max(np.abs(seg)) + 1e-12)
    return np.clip(seg, -thr, thr)


def speed(seg, rate):                       # rate>1 = faster (fewer samples), <1 = slower
    n = max(8, int(len(seg) / rate))
    return np.interp(np.linspace(0, len(seg) - 1, n), np.arange(len(seg)), seg)


def lowpass(seg, k=9):                       # moving-average = crude muffling (distance/mic)
    return np.convolve(seg, np.ones(k) / k, mode="same")


PERTURB = {
    "noise@20dB": lambda s: add_noise(s, 20),
    "noise@10dB": lambda s: add_noise(s, 10),
    "clip@0.5 (saturation)": lambda s: clip_sat(s, 0.5),
    "speed x0.8 (slower)": lambda s: speed(s, 0.8),
    "speed x1.25 (faster)": lambda s: speed(s, 1.25),
    "lowpass (mic/distance)": lambda s: lowpass(s, 9),
}


def main():
    out = open(ROOT / "logs" / "research-exp04-20260705.log", "w", encoding="utf-8", buffering=1)
    def log(*a): print(*a); print(*a, file=out)
    data = load("20260704-105511")
    segs = [s for L in LETTERS for s in data[L]]
    log(f"EXP-04 SENSITIVITY  ({len(segs)} clips; Delta in std-devs of each rep's own spread; LOWER=robust)\n")
    header = f"  {'perturbation':24}" + "".join(f"{r:>12}" for r in REPS)
    log(header)
    for rname, fn in REPS.items():
        pass
    # precompute originals + z-score params per rep
    orig = {r: np.vstack([fn(s) for s in segs]).astype(np.float64) for r, fn in REPS.items()}
    zmu = {r: orig[r].mean(0) for r in REPS}
    zsd = {r: orig[r].std(0) + 1e-9 for r in REPS}
    rows = {}
    for pname, pfn in PERTURB.items():
        deltas = {r: [] for r in REPS}
        for i, s in enumerate(segs):
            ps = pfn(s)
            for r, fn in REPS.items():
                v0 = (orig[r][i] - zmu[r]) / zsd[r]
                v1 = (fn(ps) - zmu[r]) / zsd[r]
                deltas[r].append(float(np.linalg.norm(v1 - v0)))
        rows[pname] = {r: float(np.mean(deltas[r])) for r in REPS}
        log(f"  {pname:24}" + "".join(f"{rows[pname][r]:>12.2f}" for r in REPS))
    # average sensitivity per rep
    log("  " + "-" * (24 + 12 * len(REPS)))
    log(f"  {'AVG sensitivity':24}" + "".join(
        f"{np.mean([rows[p][r] for p in PERTURB]):>12.2f}" for r in REPS))
    log("\nReads: lower row value = that representation barely moves under that nuisance = robust.")
    log("This EXPLAINS accuracy (WHY), and probes GEOMETRY (which nuisance deforms the space). n=49/1spk.")
    log("DONE")
    out.close()


if __name__ == "__main__":
    main()
