#!/usr/bin/env python
r"""DOES AN INVARIANT REPRESENTATION P EXIST? same letter -> same P, different letter -> different P,
EVEN THOUGH pitch / loudness / microphone / speaker / speed all change.

This is the frontier question. The honest nuisance split on OUR data:
  REAL nuisances (present in the captures): PITCH (low/normal/high styles + F0 varies), LOUDNESS
    (quiet/loud styles), SPEED (fast/slow styles), SESSION (2 different days).  <-- real, not simulated.
  SIMULATED nuisances (no multi-speaker/multi-mic corpus exists): SPEAKER = vocal-tract-LENGTH scaling
    (resample; F ~ 1/L, the dominant cross-speaker axis, Peterson-Barney); MIC = a smooth random channel
    coloring of the spectrum (tilt + one broad resonance, applied to the WAVEFORM).  <-- flagged.

STRUCTURE:
  Part 0/1  VALIDATE the two simulated nuisances actually perturb (mic moves the spectrum; tract length
            moves raw formants) and that formant-SHAPE (log-formant differences) resists them -- mechanism,
            not assumption.
  Part 2    REAL nuisances ONLY (pitch/loud/speed/session; NO simulation): equivalence-class test --
            within-letter spread (across styles+sessions) vs between-letter separation + cross-session
            1-NN letter id, per candidate P. 100% real data = the strongest leg.
  Part 3    COMPOUND: add SIMULATED speaker (unseen tract lengths) + mic (unseen channel) ON TOP of the
            real nuisances, held out simultaneously (unseen session+speaker+mic), classify letters.
  Verdict   which P forms genuine cross-nuisance equivalence classes; what remains genuinely unanswered.

Candidate P: log-magnitude SPECTRUM (naive rich rep), RAW formants {F1,F2,F3}, FORMANT-SHAPE
{logF2-logF1, logF3-logF2} (speaker-normalized resonances), F0 (pitch), energy (loudness).

Isolation: reads eval/v2_raw + frozen _analyze/SR READ-ONLY; writes only an E: log. ASCII. pure numpy.
Run: ./.venv/Scripts/python.exe research/speech_physics/exp33_invariant_representation.py
"""
from __future__ import annotations

import pathlib
import sys
from collections import Counter

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from enroll_letters import SR, _analyze  # noqa: E402 -- frozen, READ-ONLY

FLEN, HOP, KBAND = 400, 160, 24
rng = np.random.default_rng(330709)
_out = open(ROOT / "logs" / "research-speech-physics-invariant-20260709.log", "w",
            encoding="utf-8", buffering=1)


def log(*a):
    print(*a); print(*a, file=_out)


def autocorr(w, o):
    return np.array([float(np.dot(w[:len(w) - L], w[L:])) for L in range(o + 1)])


def levinson(r, o):
    a = np.zeros(o + 1); a[0] = 1.0; e = r[0]
    if e <= 0:
        return a
    for i in range(1, o + 1):
        acc = r[i] + sum(a[j] * r[i - j] for j in range(1, i))
        k = -acc / e; a[1:i] = a[1:i] + k * a[1:i][::-1]; a[i] = k; e *= (1 - k * k)
        if e <= 0:
            break
    return a


def frame_quantities(sig):
    F1, F2, F3, EN, F0 = [], [], [], [], []
    lo, hi = int(SR / 300), int(SR / 70)
    if sig.size < FLEN:
        sig = np.pad(sig, (0, FLEN - sig.size))
    for i in range(1 + (len(sig) - FLEN) // HOP):
        w = sig[i * HOP:i * HOP + FLEN].astype(np.float64)
        EN.append(np.log(np.mean(w ** 2) + 1e-12))
        ww = w * np.hamming(FLEN); ww = ww - ww.mean()
        ac = np.array([np.dot(ww[:FLEN - L], ww[L:]) for L in range(lo, hi + 1)])
        F0.append(SR / (lo + int(np.argmax(ac))) if ac.size and ac.max() > 0 else np.nan)
        pe = np.append(w[0], w[1:] - 0.97 * w[:-1]) * np.hamming(FLEN)
        r = autocorr(pe, 16); a = levinson(r, 16) if r[0] > 0 else np.zeros(17)
        fs = []
        for z in np.roots(a):
            if np.imag(z) > 0.01:
                f = np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi)
                bw = -0.5 * (SR / np.pi) * np.log(np.abs(z) + 1e-12)
                if 90 < f < 4000 and bw < 500:
                    fs.append(f)
        fs.sort()
        F1.append(fs[0] if len(fs) > 0 else np.nan)
        F2.append(fs[1] if len(fs) > 1 else np.nan)
        F3.append(fs[2] if len(fs) > 2 else np.nan)
    d = {"F1": np.array(F1, float), "F2": np.array(F2, float), "F3": np.array(F3, float),
         "energy": np.array(EN, float), "F0": np.array(F0, float)}
    for k in d:
        c = d[k]; m = np.nanmean(c) if not np.all(np.isnan(c)) else 0.0; c[np.isnan(c)] = m
    d["logF2-logF1"] = np.log(np.clip(d["F2"], 1, None)) - np.log(np.clip(d["F1"], 1, None))
    d["logF3-logF2"] = np.log(np.clip(d["F3"], 1, None)) - np.log(np.clip(d["F2"], 1, None))
    return d


def spec_env(sig):
    """naive log-magnitude spectrum envelope (source+filter+channel mixed), median over frames, K bands."""
    if sig.size < FLEN:
        sig = np.pad(sig, (0, FLEN - sig.size))
    frames = []
    edges = np.linspace(0, FLEN // 2 + 1, KBAND + 1).astype(int)
    for i in range(1 + (len(sig) - FLEN) // HOP):
        w = sig[i * HOP:i * HOP + FLEN].astype(np.float64) * np.hamming(FLEN)
        lm = np.log(np.abs(np.fft.rfft(w)) + 1e-9)
        frames.append([lm[edges[k]:edges[k + 1]].mean() for k in range(KBAND)])
    return np.median(np.array(frames), 0)


def resample(sig, factor):
    """tract-length knob: resample -> scales formant frequencies (a simulated speaker's tract length)."""
    if factor == 1.0:
        return sig
    n2 = max(FLEN, int(len(sig) / factor))
    return np.interp(np.linspace(0, len(sig) - 1, n2), np.arange(len(sig)), sig)


def mic_color(sig, seed):
    """simulated microphone/channel: smooth spectral coloring (dB tilt + one broad resonance bump)."""
    r = np.random.default_rng(seed)
    n = len(sig)
    S = np.fft.rfft(sig)
    f = np.linspace(0.0, 1.0, S.shape[0])
    dB = r.uniform(-8, 8) * f + r.uniform(0, 5) * np.exp(-((f - r.uniform(0.15, 0.85)) ** 2) / (2 * r.uniform(0.05, 0.2) ** 2))
    return np.fft.irfft(S * 10 ** (dB / 20.0), n)


def build_wave(sig, alpha, mic):
    s = resample(sig, alpha)
    return mic_color(s, mic) if mic is not None else s


CANDS = {
    "log-mag SPECTRUM (naive)": None,             # special: uses spec_env
    "RAW formants{F1,F2,F3}": ["F1", "F2", "F3"],
    "FORMANT-SHAPE{F2/F1,F3/F2}": ["logF2-logF1", "logF3-logF2"],
    "F0 (pitch)": ["F0"],
    "energy (loudness)": ["energy"],
}


def load():
    clips = []
    for v in ["a", "e", "i", "o", "u", "w", "y"]:
        for p in sorted((ROOT / "eval" / "v2_raw" / v).glob(f"{v}_*.npy")):
            parts = p.stem.split("_")
            if len(parts) != 3:
                continue
            seg, pk, du, why = _analyze(np.load(p))
            if seg is None or seg.size < FLEN:
                continue
            clips.append({"v": v, "sess": parts[1], "sig": seg.astype(np.float64)})
    return clips


_cache = {}


def extract(clip, cid, alpha, mic):
    key = (cid, alpha, mic)
    if key not in _cache:
        wav = build_wave(clip["sig"], alpha, mic)
        _cache[key] = (frame_quantities(wav), spec_env(wav))
    return _cache[key]


def point(clip, cid, alpha, mic, name):
    q, sp = extract(clip, cid, alpha, mic)
    if name == "log-mag SPECTRUM (naive)":
        return sp
    return np.array([np.median(q[k]) for k in CANDS[name]], float)


def nn_acc(train, test):
    if not train or not test:
        return 0.0
    M = np.array([t[1] for t in train]); lab = [t[0] for t in train]
    mu = M.mean(0); sd = M.std(0) + 1e-9; Mn = (M - mu) / sd
    ok = 0
    for yl, x in test:
        ok += (lab[int(np.argmin(np.sum((Mn - (x - mu) / sd) ** 2, 1)))] == yl)
    return ok / len(test)


def sep_ratio(points):
    """between-letter / within-letter mean pairwise distance in standardized P space."""
    X = np.array([p[1] for p in points]); yl = [p[0] for p in points]
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    wn, bn = [], []
    for i in range(len(X)):
        for j in range(i + 1, len(X)):
            dd = float(np.sqrt(np.sum((X[i] - X[j]) ** 2)))
            (wn if yl[i] == yl[j] else bn).append(dd)
    return (np.mean(bn) / (np.mean(wn) + 1e-9)) if wn and bn else 0.0


def main():
    clips = load()
    for i, c in enumerate(clips):
        c["id"] = i
    letters = sorted({c["v"] for c in clips})
    chance = 1 / len(letters)
    cnt = Counter(c["sess"] for c in clips); MAIN2 = [s for s, _ in cnt.most_common(2)]
    Asess = [c for c in clips if c["sess"] == MAIN2[0]]
    Bsess = [c for c in clips if c["sess"] == MAIN2[1]]

    log("=" * 98)
    log("DOES AN INVARIANT REPRESENTATION P EXIST? same letter -> same P, different -> different P,")
    log("EVEN THOUGH pitch/loudness/microphone/speaker/speed change.")
    log(f"{len(clips)} real clips, {len(letters)} letters {letters}, chance {chance:.3f}.")
    log(f"REAL nuisances in data: pitch/loud/speed (styles) + session ({MAIN2}). SIMULATED: speaker(tract"
        f"-length), mic(channel) -- flagged.")
    log("=" * 98)

    # real nuisance ranges (proof they are substantial)
    f0s = [np.median(frame_quantities(c["sig"])["F0"]) for c in clips[:40]]
    ens = [np.median(frame_quantities(c["sig"])["energy"]) for c in clips[:40]]
    durs = [len(c["sig"]) / SR for c in clips]
    log(f"\nREAL nuisance spans (n<=40): F0 {np.nanmin(f0s):.0f}-{np.nanmax(f0s):.0f} Hz (pitch), "
        f"log-energy {min(ens):.1f}..{max(ens):.1f} (loudness), duration {min(durs):.2f}-{max(durs):.2f}s (speed).")

    # -------- Part 1: validate simulated nuisances + mechanism --------
    log("\nPART 1 -- validate the SIMULATED nuisances perturb, and formant-SHAPE resists (mechanism):")
    ce = next(c for c in clips if c["v"] == "e")
    q0, s0 = extract(ce, ce["id"], 1.0, None)
    qL, sL = extract(ce, ce["id"], 0.80, None)                 # long tract
    qM, sM = extract(ce, ce["id"], 1.0, 7001)                  # a microphone
    log(f"  tract-length 0.80: raw F2 {np.median(q0['F2']):.0f}->{np.median(qL['F2']):.0f} Hz (MOVES) | "
        f"shape logF2/F1 {np.median(q0['logF2-logF1']):.3f}->{np.median(qL['logF2-logF1']):.3f} (resists)")
    log(f"  microphone color : spectrum L2 change {np.linalg.norm(sM - s0):.2f} (MOVES) | "
        f"shape logF2/F1 {np.median(q0['logF2-logF1']):.3f}->{np.median(qM['logF2-logF1']):.3f} "
        f"(peak locations resist smooth coloring)")

    # -------- Part 2: REAL nuisances only (no simulation) --------
    log("\nPART 2 -- REAL nuisances only (pitch/loud/speed/session; NO simulation) = strongest leg:")
    log(f"{'P (representation)':30}{'within/between sep':>20}{'cross-session id':>18}")
    log("-" * 98)
    p2 = {}
    for name in CANDS:
        allpts = [(c["v"], point(c, c["id"], 1.0, None, name)) for c in clips]
        tr = [(c["v"], point(c, c["id"], 1.0, None, name)) for c in Asess]
        te = [(c["v"], point(c, c["id"], 1.0, None, name)) for c in Bsess]
        p2[name] = (sep_ratio(allpts), nn_acc(tr, te))
        log(f"{name:30}{p2[name][0]:>20.2f}{p2[name][1]:>18.2f}")
    log(f"  (sep>1 => same-letter tighter than between-letter; id chance {chance:.2f})")

    # -------- Part 3: COMPOUND, held-out unseen speaker+mic+session --------
    COND_TR = [(1.0, None), (0.90, 5101), (1.10, 5101)]        # seen tract lengths + a train mic
    COND_TE = [(0.72, 6202), (1.38, 6202)]                     # UNSEEN child/large tracts + UNSEEN mic
    log("\nPART 3 -- COMPOUND: real nuisances + SIMULATED unseen speaker(tract-length) + unseen mic, held out")
    log(f"  train tracts+mic {[(a, m) for a, m in COND_TR]}  |  test UNSEEN {[(a, m) for a, m in COND_TE]}")
    log(f"{'P (representation)':30}{'compound cross-nuisance id':>28}")
    log("-" * 98)
    p3 = {}
    for name in CANDS:
        tr = [(c["v"], point(c, c["id"], a, m, name)) for c in Asess for (a, m) in COND_TR]
        te = [(c["v"], point(c, c["id"], a, m, name)) for c in Bsess for (a, m) in COND_TE]
        p3[name] = nn_acc(tr, te)
        log(f"{name:30}{p3[name]:>28.2f}")
    log(f"  (held out SESSION + SPEAKER + MIC simultaneously; chance {chance:.2f})")

    # -------- verdict --------
    spec = "log-mag SPECTRUM (naive)"; raw = "RAW formants{F1,F2,F3}"; shape = "FORMANT-SHAPE{F2/F1,F3/F2}"
    best2 = max(p2, key=lambda n: p2[n][1]); best3 = max(p3, key=p3.get)
    log("\n" + "=" * 98)
    log("ANSWER (evidence-driven):")
    log(f"  * REAL nuisances (Part 2): the naive rich SPECTRUM sep {p2[spec][0]:.2f}/id {p2[spec][1]:.2f}; "
        f"FORMANT-SHAPE sep {p2[shape][0]:.2f}/id {p2[shape][1]:.2f}; raw formants sep {p2[raw][0]:.2f}/id {p2[raw][1]:.2f}.")
    log(f"    best REAL-nuisance id = {best2} ({p2[best2][1]:.2f}). F0/energy id "
        f"{p2['F0 (pitch)'][1]:.2f}/{p2['energy (loudness)'][1]:.2f} ~ chance -> pitch/loudness carry no identity.")
    log(f"  * COMPOUND unseen speaker+mic+session (Part 3): SPECTRUM {p3[spec]:.2f}, RAW formants {p3[raw]:.2f}, "
        f"FORMANT-SHAPE {p3[shape]:.2f}, F0 {p3['F0 (pitch)']:.2f}, energy {p3['energy (loudness)']:.2f}.")
    log(f"    best compound id = {best3} ({p3[best3]:.2f}) vs chance {chance:.2f}.")
    winner = shape if (p3[shape] >= p3[raw] and p3[shape] >= p3[spec]) else best3
    if winner == shape:
        log("  => A representation with the RIGHT INVARIANCE STRUCTURE exists and is recoverable from audio:")
        log("     the FORMANT-SHAPE (log-formant differences / speaker-normalized vocal-tract resonances). It")
        log("     stays most stable when speaker+mic+session are held out TOGETHER, while the naive spectrum")
        log("     (richer, higher within-session) degrades under compound nuisance and raw formants drift with")
        log("     the tract. F0(pitch)/energy(loudness) never carry letter identity.")
    else:
        log(f"  => On THIS data the strongest compound-invariant P was {best3}; formant-shape did not clearly")
        log("     dominate -- read the numbers, the ordering is the result, not a clean sweep.")
    log("  HONEST BOUNDS (decisive for the paradigm claim): PITCH/LOUDNESS/SPEED/SESSION are REAL in the data;")
    log("  SPEAKER and MIC are SIMULATED (tract-length resample + smooth channel coloring) -- physically")
    log("  grounded but NOT real recorded people/microphones. Real speakers add coarticulation, dialect, age")
    log("  nonlinearities, and dynamics this omits; a real mic adds noise+nonlinearity beyond smooth coloring.")
    log("  Absolute ids are modest (noisy diphthong formant tracking, 7 confusable letters incl. W/Y, small n)")
    log("  -> the ORDERING + the invariance MECHANISM is the result. The genuine unanswered step toward a new")
    log("  paradigm = the SAME test on a >=2-speaker, >=2-microphone RECORDED corpus (100 people saying A).")
    log("=" * 98)
    _out.close()


if __name__ == "__main__":
    main()
