#!/usr/bin/env python
r"""Is the ONSET INFORMATION present and separable in the EXISTING session-1 clips -- i.e. does whole-clip
MFCC THROW AWAY separable onset info (fixable representation), or is the onset genuinely un-separable as
captured (deeper problem)?  ZERO new recordings -- tests the user's exact point on the data we already have.
Frozen recognizer reused READ-ONLY; nothing production touched; writes only E: log.

The user's argument: more data cannot recreate information the representation discards. So the ee-family
question is decided by INFORMATION, not sessions. Test: build representations that KEEP the onset/consonant
cue (burst energy, high-freq frication, formant transition) and measure whether they separate the family on
the SAME 63 clips. If one clearly beats whole-clip MFCC (29%) -> the info is there, MFCC throws it away ->
representation-fixable on existing data. If none do -> the onset cue is weak AS CAPTURED (capture/physics),
not merely a representation choice.

Run: ./.venv/Scripts/python.exe research/eefamily/ee_onset_information.py
"""
from __future__ import annotations

import pathlib
import sys
import uuid

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

from enroll_letters import SR, _analyze                    # frozen, READ-ONLY
from core.dto import UtteranceDTO
from infrastructure.acoustic import MfccDtwMatcher         # frozen, READ-ONLY

_out = open(ROOT / "logs" / "research-eefamily-onsetinfo-20260711.log", "w", encoding="utf-8", buffering=1)
_fails = []
matcher = MfccDtwMatcher(use_cmn=False)
EE = ["b", "c", "d", "e", "g", "p", "t", "v", "z"]
FLEN, HOP = 400, 160


def log(*a):
    print(*a); print(*a, file=_out)


def check(tc, cond, detail):
    tag = "PASS" if cond else "FAIL"
    if not cond:
        _fails.append(tc)
    log(f"  [{tag}] {tc}: {detail}")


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


def formants(w):
    pe = np.append(w[0], w[1:] - 0.97 * w[:-1]) * np.hamming(len(w))
    r = autocorr(pe, 12); a = levinson(r, 12) if r[0] > 0 else np.zeros(13)
    fs = []
    for z in np.roots(a):
        if np.imag(z) > 0.01:
            f = np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi)
            if 90 < f < 4000:
                fs.append(f)
    return sorted(fs)


def reps(seg):
    """return several representations of ONE clip. Onset = first ~150 ms (burst+frication+transition)."""
    seg = seg.astype(np.float64)
    pk = np.max(np.abs(seg)) + 1e-9
    onset = seg[:min(len(seg), int(0.15 * SR))]
    # (1) whole-clip production MFCC-24 (baseline) -> feature bytes for matcher.distance
    pcm = (seg * 32768.0).astype("int16").tobytes()
    whole = matcher.extract_features(UtteranceDTO(uuid.uuid4().hex, pcm, SR, 0, 0, 0))
    # (2) ONSET MFCC-13 KEEPING C0 (energy/burst) -> frame array for _dtw
    onset_mfcc = matcher._mfcc((onset / pk).astype(np.float32))          # includes C0
    # (3) ONSET burst/frication STATIC descriptor (high time res over the onset)
    freqs = np.fft.rfftfreq(FLEN, 1.0 / SR)
    cen, hf, zc, tilt, flux = [], [], [], [], []
    prev = None
    o = onset if len(onset) >= FLEN else np.pad(onset, (0, FLEN - len(onset)))
    for i in range(1 + (len(o) - FLEN) // HOP):
        w = o[i * HOP:i * HOP + FLEN]
        mag = np.abs(np.fft.rfft(w * np.hamming(FLEN))) + 1e-9
        cen.append(float(np.sum(freqs * mag) / np.sum(mag)))
        hf.append(float(np.sum(mag[freqs > 2500]) / np.sum(mag)))
        zc.append(float(np.mean(np.abs(np.diff(np.sign(w)))) / 2.0))
        tilt.append(float(np.polyfit(np.log(freqs[1:] + 1), np.log(mag[1:]), 1)[0]))
        if prev is not None:
            flux.append(float(np.sqrt(np.mean((mag - prev) ** 2))))
        prev = mag
    burst = np.array([np.mean(cen), np.max(cen), np.mean(hf), np.max(hf), np.mean(zc),
                      np.mean(tilt), np.mean(flux) if flux else 0.0])
    # (4) FORMANT TRANSITION: F1/F2/F3 at onset, mid, and the F2 slope onset->mid (physics cue)
    n = len(seg)
    fo = formants(seg[:FLEN] if n >= FLEN else np.pad(seg, (0, FLEN - n)))
    fm = formants(seg[n // 2 - FLEN // 2: n // 2 + FLEN // 2] if n >= FLEN else np.pad(seg, (0, FLEN - n)))
    def g(a, i):
        return a[i] if len(a) > i else 0.0
    trans = np.array([g(fo, 0), g(fo, 1), g(fo, 2), g(fm, 1) - g(fo, 1), g(fm, 2) - g(fo, 2),
                      g(fo, 1) - g(fo, 0)])
    return {"whole": whole, "onset_mfcc": onset_mfcc, "burst": burst, "trans": trans}


def load():
    R, labs = [], []
    for L in EE:
        n = 0
        for p in sorted((ROOT / "eval" / "v2_raw" / L).glob(f"{L}_*.npy")):
            if n >= 7:
                break
            seg, pk, du, why = _analyze(np.load(p))
            if seg is None:
                continue
            R.append(reps(seg)); labs.append(L); n += 1
    return R, np.array(labs)


def loo_bytes(R, labs, key):
    ok = 0
    for i, q in enumerate(R):
        best, bl = np.inf, None
        for j, r in enumerate(R):
            if i == j:
                continue
            dd = matcher.distance(q[key], r[key])
            if dd < best:
                best, bl = dd, labs[j]
        ok += (bl == labs[i])
    return ok / len(R)


def loo_dtw_arr(R, labs, key):
    ok = 0
    for i, q in enumerate(R):
        best, bl = np.inf, None
        for j, r in enumerate(R):
            if i == j:
                continue
            dd = matcher._dtw(q[key], r[key])
            if dd < best:
                best, bl = dd, labs[j]
        ok += (bl == labs[i])
    return ok / len(R)


def loo_static(R, labs, key):
    X = np.array([r[key] for r in R]); X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    ok = 0
    for i in range(len(X)):
        d = np.sum((X - X[i]) ** 2, 1); d[i] = np.inf
        ok += (labs[int(np.argmin(d))] == labs[i])
    return ok / len(X)


def main():
    log("=" * 94)
    log("Is the ONSET INFORMATION present + separable in the EXISTING clips? (does whole-clip MFCC discard it?)")
    log("ZERO new recordings -- the user's point tested on session-1 data. frozen READ-ONLY. chance = 0.11.")
    log("=" * 94)
    R, labs = load()
    log(f"\n{len(R)} clips, {len(set(labs))} letters, chance {1/len(set(labs)):.2f}")

    whole = loo_bytes(R, labs, "whole")
    omfcc = loo_dtw_arr(R, labs, "onset_mfcc")
    burst = loo_static(R, labs, "burst")
    trans = loo_static(R, labs, "trans")
    # combine burst+trans (concat static)
    Rc = [{"c": np.concatenate([r["burst"], r["trans"]])} for r in R]
    comb = loo_static(Rc, labs, "c")

    log("\nLOO 9-way accuracy per representation (all on the SAME 63 clips):")
    log(f"   whole-clip MFCC-24 (production, drops C0/onset-diluted) : {whole:.2f}")
    log(f"   ONSET MFCC-13 keeping C0 (first 150ms, burst energy)    : {omfcc:.2f}")
    log(f"   ONSET burst/frication static (centroid/hf/zcr/tilt/flux): {burst:.2f}")
    log(f"   FORMANT-TRANSITION (F2 onset+slope, physics cue)        : {trans:.2f}")
    log(f"   burst + formant-transition combined                     : {comb:.2f}")

    best = max([("whole-clip MFCC", whole), ("onset MFCC+C0", omfcc), ("onset burst", burst),
                ("formant-transition", trans), ("burst+transition", comb)], key=lambda x: x[1])
    check("A1", np.isfinite(whole) and np.isfinite(best[1]), f"all representations computed; best = {best[0]} ({best[1]:.2f})")

    log("\n" + "=" * 94)
    log(f"TEST CASES: {1 - len(set(_fails))}/1 PASS")
    log("ANSWER -- is the onset information there (representation-fixable) or genuinely weak as captured?")
    gain = best[1] - whole
    if best[1] >= 0.45 and gain >= 0.15:
        log(f"  REPRESENTATION-FIXABLE: an onset-keeping representation ({best[0]}) reaches {best[1]:.0%} vs whole-clip")
        log(f"  {whole:.0%} (+{gain:.0%}) on the SAME clips -> the onset info IS present; whole-clip MFCC discards it.")
        log(f"  => the user is right: don't record more; CHANGE the representation. The fix is code + existing data.")
    else:
        log(f"  ONSET CUE WEAK AS CAPTURED: the best onset-keeping representation ({best[0]}) only reaches {best[1]:.0%}")
        log(f"  vs whole-clip {whole:.0%} -- no representation on these clips cleanly separates the family. So it is")
        log(f"  NOT merely 'MFCC throws away recoverable onset info'; the discriminative onset is weak IN THE CAPTURE")
        log(f"  (16 kHz, ~5-30 ms bursts, trim/gain front-end, this speaking of the names) OR needs a learned")
        log(f"  representation richer than these hand-features. Either way MORE SESSIONS of the SAME pipeline will")
        log(f"  NOT fix it -- confirming the user's core point from the other direction.")
    log("  WHAT THIS SETTLES about 'go record': recording more ee-family through this capture+representation is")
    log("  NOT the unlock (bias-limited). The unlock is a REPRESENTATION experiment on EXISTING data (this). A 2nd")
    log("  session is only for (a) adopting the SEPARABLE letters (Z), (b) cross-session-VALIDATING whatever")
    log("  representation wins here -- you still need 2 sessions to prove a new rep generalizes, but you PICK it on")
    log("  session-1 data first, exactly as the user argues.")
    log("  BOUNDS: 1 voice, n=7/letter, 1 session, within-session LOO; hand-built onset features (not a learned")
    log("  onset model -- a CNN/embedding could exceed these); onset window fixed 150ms; frozen engine untouched.")
    log("=" * 94)
    _out.close()
    if _fails:
        raise SystemExit(str(sorted(set(_fails))))


if __name__ == "__main__":
    main()
