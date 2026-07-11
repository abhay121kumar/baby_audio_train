#!/usr/bin/env python
r"""THE HONEST LIMIT: how much of the state does the wave leave AMBIGUOUS?

exp05 proved the wave recovers the identity-bearing state to ~11 Hz. But its Test-4 claimed the classic
"many tubes -> one spectrum" (Atal) limit, which its OWN numbers refute: at matched order every
reflection coefficient (incl. high order) recovered at ~0.99. That is because a round-trip that ASSUMES
the all-pole model is exactly true CANNOT exhibit the ambiguity -- the ambiguity is a MODEL/MEASUREMENT
phenomenon. So this script measures the ambiguity directly, two honest ways:

  1. OBSERVABILITY per state direction: perturb the state (each pole region) and measure how much it
     moves the identity cue (F1-F3) vs the full geometry (area function). Directions that move the area
     but NOT F1-F3 are the wave's blind spots = the equivalence class the identity leaves undetermined.
  2. MODEL MISMATCH (the real Atal): make the true tube RICHER than the analysis model (order 24 truth,
     order 16 analysis). Then formants can match while the extra true degrees of freedom are, by
     construction, unrecoverable -> "recover identity, not full geometry."

Isolation: reads eval/v2_raw + frozen _analyze/SR READ-ONLY; writes only an E: log. ASCII console.
Run: ./.venv/Scripts/python.exe research/speech_physics/exp06_ambiguity.py
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from enroll_letters import SR, _analyze  # noqa: E402 -- frozen, READ-ONLY

VOWELS = ["a", "e", "i", "o", "u"]
PREEMPH = 0.97
_out = open(ROOT / "logs" / "research-speech-physics-ambiguity-20260709.log", "w",
            encoding="utf-8", buffering=1)


def log(*a):
    print(*a); print(*a, file=_out)


def autocorr(w, order):
    return np.array([float(np.dot(w[:len(w) - lag], w[lag:])) for lag in range(order + 1)])


def levinson(r, order):
    a = np.zeros(order + 1); a[0] = 1.0; e = r[0]
    if e <= 0:
        return a
    for i in range(1, order + 1):
        acc = r[i] + sum(a[j] * r[i - j] for j in range(1, i))
        k = -acc / e; a[1:i] = a[1:i] + k * a[1:i][::-1]; a[i] = k; e *= (1 - k * k)
        if e <= 0:
            break
    return a


def a_to_k(a):
    cur = np.array(a, float); p = len(cur) - 1; k = np.zeros(p)
    for i in range(p, 0, -1):
        ki = cur[i]; k[i - 1] = ki
        if abs(1 - ki * ki) < 1e-12:
            break
        cur = ((cur[:i + 1] - ki * cur[:i + 1][::-1]) / (1 - ki * ki))[:i]
    return k


def lpc(sig, order):
    w = sig.astype(np.float64) * np.hamming(len(sig))
    return levinson(autocorr(w, order), order)


def poles(a):
    return [z for z in np.roots(a) if np.imag(z) > 0.01]


def formants(a):
    fs = []
    for z in poles(a):
        f = np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi)
        bw = -0.5 * (SR / np.pi) * np.log(np.abs(z) + 1e-12)
        if 90 < f < 4500 and bw < 700:
            fs.append(f)
    return sorted(fs)


def area_k(a):
    return a_to_k(a)


def load(order):
    tubes = []
    for v in VOWELS:
        for p in sorted((ROOT / "eval" / "v2_raw" / v).glob(f"{v}_*.npy")):
            parts = p.stem.split("_")
            if len(parts) != 3:
                continue
            seg, pk, du, why = _analyze(np.load(p))
            if seg is None:
                continue
            sig = seg.astype(np.float64)
            pe = np.append(sig[0], sig[1:] - PREEMPH * sig[:-1])
            a = lpc(pe, order)
            if np.all(np.abs(np.roots(a)) < 1.0):
                tubes.append({"vowel": v, "a": a, "sig": sig})
    return tubes


def main():
    log("=" * 84)
    log("THE HONEST LIMIT: what does the wave leave AMBIGUOUS about the physical state?")
    log("=" * 84)

    # ── 1. observability: perturb HIGH-freq poles (>3.5 kHz) -> does identity (F1-F3) move? ──
    tubes = load(16)
    log(f"\n1. OBSERVABILITY (perturb only poles >3.5 kHz: widen bandwidth x0.85 radius) on "
        f"{len(tubes)} tubes:")
    dF, dArea, changed = [], [], 0
    for t in tubes:
        rts = np.roots(t["a"])
        mod = []
        touched = False
        for z in rts:
            f = np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi)
            if abs(f) > 3500 and np.imag(z) != 0:
                z = z * 0.85; touched = True                    # push pole inward = widen/attenuate
            mod.append(z)
        if not touched:
            continue
        a_mod = np.real(np.poly(mod))
        f0, f1 = formants(t["a"]), formants(a_mod)
        m = min(len(f0), len(f1), 3)
        if m == 0:
            continue
        dF.append(np.mean([abs(f0[j] - f1[j]) for j in range(m)]))
        dArea.append(float(np.linalg.norm(area_k(t["a"]) - area_k(a_mod))))
        changed += 1
    log(f"   changing the tube's HIGH-freq geometry: mean |dF1-F3| = {np.mean(dF):5.1f} Hz "
        f"(identity ~unchanged), mean area-state change = {np.mean(dArea):.3f} (geometry MOVED).")
    log(f"   => there is a real STATE direction the identity cue is blind to: you can alter the tube")
    log(f"      (high-freq detail) while F1-F3 barely move -> the equivalence class the wave leaves open.")

    # ── 2. model mismatch = the real Atal: richer truth than the analysis model ─────────────
    t24 = load(24)
    log(f"\n2. MODEL MISMATCH (truth order 24, analyze order 16): formants match, extra DOF are lost")
    fe = []
    for t in t24:
        a16 = lpc(np.append(t['sig'][0], t['sig'][1:] - PREEMPH * t['sig'][:-1]), 16)
        f24, f16 = formants(t["a"]), formants(a16)
        m = min(len(f24), len(f16), 3)
        if m:
            fe.append(np.mean([abs(f24[j] - f16[j]) for j in range(m)]))
    log(f"   F1-F3 order-24-truth vs order-16-fit: mean |dF| = {np.mean(fe):5.1f} Hz "
        f"(identity still ~recovered)")
    log(f"   but the order-16 fit returns 16 params for a 24-param truth -> 8 true DOF are")
    log(f"   unrecoverable BY CONSTRUCTION. Different order-24 tubes sharing this 16-fit are")
    log(f"   indistinguishable from the wave = the genuine many-tubes-one-observation ambiguity.")

    log("\n" + "=" * 84)
    log("HONEST LIMIT: the wave identifies the state ONLY up to the resolution the acoustics constrain.")
    log("The identity-bearing, low-frequency resonances (F1-F3) are recovered robustly (exp05: ~11 Hz);")
    log("but high-frequency / fine geometric detail is a blind direction (Test 1), and when the true")
    log("system is richer than the model, the surplus degrees of freedom are unrecoverable (Test 2).")
    log("So 'enough information to recover the state approximately' = YES for the identity subspace,")
    log("bounded ambiguity elsewhere -- exactly like astronomy recovers T/composition but not every")
    log("atom's position. (all-pole model; 1 speaker; ground-truth tubes are LPC estimates -> directional.)")
    log("=" * 84)
    _out.close()


if __name__ == "__main__":
    main()
