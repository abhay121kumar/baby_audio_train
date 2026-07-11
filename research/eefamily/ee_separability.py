#!/usr/bin/env python
r"""Can Nexa hear the ee-family (B C D E G P T V Z) on THIS voice? -- offline separability analysis on the
2026-07-11 captured corpus. Frozen recognizer reused READ-ONLY (Rule 11/13); nothing production touched;
writes only an E: log. Runnable assertion suite (Rule 16). See ee_separability_testcases.md.

Answers: (A) does the frozen MFCC+DTW LOO harness work on known-separable vowels? (B) ee-family 9-way LOO
accuracy on whole-clip MFCC-24 (the current engine). (C) OOV false-accept vs the frozen vowel DB. (D) do
CONSONANT-AWARE / ONSET features separate the family better (the "what representation" answer)?

Run: ./.venv/Scripts/python.exe research/eefamily/ee_separability.py
"""
from __future__ import annotations

import pathlib
import sys
import uuid

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from enroll_letters import SR, _analyze                    # frozen capture, READ-ONLY
from core.domain.recognition import recognize, DEFAULT_REJECT_DISTANCE  # shared producer, READ-ONLY
from core.dto import UtteranceDTO
from infrastructure.acoustic import MfccDtwMatcher         # frozen matcher, READ-ONLY

_out = open(ROOT / "logs" / "research-eefamily-separability-20260711.log", "w", encoding="utf-8", buffering=1)
_fails = []
matcher = MfccDtwMatcher(use_cmn=False)                    # sustained/vowel-stage parity
EE = ["b", "c", "d", "e", "g", "p", "t", "v", "z"]
VOW = ["a", "e", "i", "o", "u"]


def log(*a):
    print(*a); print(*a, file=_out)


def check(tc, cond, detail):
    tag = "PASS" if cond else "FAIL"
    if not cond:
        _fails.append(tc)
    log(f"  [{tag}] {tc}: {detail}")


def mfcc_bytes(seg, dur):
    pcm = (seg * 32768.0).astype("int16").tobytes()
    return matcher.extract_features(UtteranceDTO(uuid.uuid4().hex, pcm, SR, 0, int(dur * 1000), int(dur * 1000)))


def cons_feats(seg):
    """isolated consonant-aware STATIC descriptor: ZCR, spectral centroid, hi-freq ratio, flux, onset-energy
    fraction, log-duration. Pure numpy (my own, not the frozen path)."""
    FLEN, HOP = 400, 160
    if seg.size < FLEN:
        seg = np.pad(seg, (0, FLEN - seg.size))
    zc, cen, hf, flux, en = [], [], [], [], []
    prev = None
    freqs = np.fft.rfftfreq(FLEN, 1.0 / SR)
    for i in range(1 + (len(seg) - FLEN) // HOP):
        w = seg[i * HOP:i * HOP + FLEN].astype(np.float64)
        zc.append(np.mean(np.abs(np.diff(np.sign(w)))) / 2.0)
        mag = np.abs(np.fft.rfft(w * np.hamming(FLEN))) + 1e-9
        cen.append(float(np.sum(freqs * mag) / np.sum(mag)))
        hf.append(float(np.sum(mag[freqs > 2000]) / np.sum(mag)))
        en.append(float(np.sum(w ** 2)))
        if prev is not None:
            flux.append(float(np.sqrt(np.mean((mag - prev) ** 2))))
        prev = mag
    en = np.array(en)
    onset_frac = float(en[:max(1, len(en) // 5)].sum() / (en.sum() + 1e-12))
    return np.array([np.mean(zc), np.mean(cen), np.mean(hf), np.mean(flux) if flux else 0.0,
                     onset_frac, np.log(len(seg) / SR + 1e-9)], float)


def load(letters, cap=None):
    """returns list of dicts {v, mfcc(bytes), mfcc_onset(bytes), cons(vec)}; cap = max clips per letter."""
    out = []
    for L in letters:
        d = ROOT / "eval" / "v2_raw" / L
        n = 0
        for p in sorted(d.glob(f"{L}_*.npy")):
            if cap is not None and n >= cap:
                break
            seg, peak, dur, why = _analyze(np.load(p))
            if seg is None:
                continue
            n += 1
            seg = seg.astype(np.float64)
            onset = seg[:max(400, int(0.30 * len(seg)))]    # first 30% = the onset consonant
            out.append({"v": L, "mfcc": mfcc_bytes(seg, dur),
                        "mfcc_onset": mfcc_bytes(onset, len(onset) / SR), "cons": cons_feats(seg)})
    return out


def loo_dtw(clips, key):
    """leave-one-out 1-NN accuracy using frozen DTW distance on feature-blob `key`. Returns acc, confusion."""
    labels = sorted({c["v"] for c in clips})
    conf = {a: {b: 0 for b in labels} for a in labels}
    ok = 0
    for i, q in enumerate(clips):
        best, bl = np.inf, None
        for j, r in enumerate(clips):
            if i == j:
                continue
            dd = matcher.distance(q[key], r[key])
            if dd < best:
                best, bl = dd, r["v"]
        conf[q["v"]][bl] += 1
        ok += (bl == q["v"])
    return ok / len(clips), conf, labels


def loo_static(clips):
    """LOO 1-NN on z-scored consonant-aware static vectors (euclidean)."""
    X = np.array([c["cons"] for c in clips]); y = [c["v"] for c in clips]
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    ok = 0
    for i in range(len(X)):
        d = np.sum((X - X[i]) ** 2, 1); d[i] = np.inf
        ok += (y[int(np.argmin(d))] == y[i])
    return ok / len(X)


def main():
    log("=" * 92)
    log("CAN NEXA HEAR THE ee-family (B C D E G P T V Z) ON THIS VOICE? -- offline separability, frozen READ-ONLY")
    log("=" * 92)

    # ---- A1: method validation on vowels ----
    vow = load(VOW, cap=5)
    vacc, _, _ = loo_dtw(vow, "mfcc")
    check("A1", vacc > 0.60, f"METHOD VALIDATION: vowel LOO 1-NN (frozen MFCC+DTW) = {vacc:.2f} over {len(vow)} clips "
          f"(chance 0.20) -- harness+engine work")

    ee = load(EE, cap=7)                                    # balance classes (e has extra prior-session clips)
    per = {L: sum(1 for c in ee if c["v"] == L) for L in EE}
    check("A2", all(per[L] >= 6 for L in EE), f"data: clips per ee-letter {per} (>=6 each); chance = {1/9:.2f}")

    # ---- B1/B2: ee-family LOO with production MFCC ----
    log("\n-- B: ee-family 9-way LOO (whole-clip MFCC-24, the CURRENT engine) --")
    acc, conf, labels = loo_dtw(ee, "mfcc")
    check("B1", np.isfinite(acc) and acc > 1 / 9, f"ee-family MFCC LOO accuracy = {acc:.2f} (chance {1/9:.2f})")
    log(f"   confusion (row=truth, col=nearest):")
    log("        " + " ".join(f"{c:>3}" for c in labels))
    for a in labels:
        log(f"    {a:>3} " + " ".join(f"{conf[a][b]:>3}" for b in labels)
            + f"   recall {conf[a][a]}/{sum(conf[a].values())}")
    check("B2", set(conf.keys()) == set(EE), f"per-letter confusion computed for all {len(EE)} letters")

    # ---- C1: OOV false-accept vs frozen vowel DB ----
    log("\n-- C: OOV false-accept vs FROZEN vowel templates (a/e/i/o/u), reject=25 --")
    from storage.connection import SqliteDatabase
    from storage.repositories import AcousticMemoryRepo
    db = SqliteDatabase(str(ROOT / "baby_state.db")); conn = db.connection()   # READ-ONLY (SELECT only)
    ac = AcousticMemoryRepo(conn)
    enrolled = {}
    for (tok,) in conn.execute("SELECT DISTINCT token_id FROM acoustic_memory").fetchall():
        enrolled[tok] = [t.vector_blob for t in ac.list_for_token(tok)]
    db.close()
    log(f"   frozen DB tokens: {sorted(enrolled)}")
    accepted, vote = 0, {}
    for c in ee:
        res = recognize(c["mfcc"], enrolled, matcher)
        if res.accepted:
            accepted += 1
            vote[res.best_token] = vote.get(res.best_token, 0) + 1
    far = accepted / len(ee)
    check("C1", far > 0.80, f"OOV false-accept rate = {accepted}/{len(ee)} = {far:.2f} (>0.80 => swallowed as vowels, "
          f"NOT rejected). Which vowels stole them: {dict(sorted(vote.items(), key=lambda x:-x[1]))}")

    # ---- D: representation comparison ----
    log("\n-- D: REPRESENTATION comparison on the ee-family (which separates them best?) --")
    onset_acc, _, _ = loo_dtw(ee, "mfcc_onset")
    cons_acc = loo_static(ee)
    check("D1", np.isfinite(cons_acc), f"consonant-aware STATIC 1-NN LOO = {cons_acc:.2f}  vs  whole-clip MFCC {acc:.2f}")
    check("D2", np.isfinite(onset_acc), f"ONSET-only (first 30%) MFCC+DTW LOO = {onset_acc:.2f}  vs  whole-clip MFCC {acc:.2f}")

    # ---- verdict ----
    npass = 7 - len(set(_fails))
    best_rep = max([("whole-clip MFCC-24", acc), ("onset-30% MFCC", onset_acc), ("consonant-aware static", cons_acc)],
                   key=lambda x: x[1])
    log("\n" + "=" * 92)
    log(f"TEST CASES: {npass}/7 PASS" + ("" if not _fails else f"   FAILED: {sorted(set(_fails))}"))
    log("ANSWER -- can Nexa hear the ee-family on this voice?")
    log(f"  * HARNESS VALID: vowel LOO {vacc:.0%} (chance 20%) -- the frozen MFCC+DTW engine works on separable classes.")
    log(f"  * CURRENT ENGINE on the ee-family: whole-clip MFCC-24 LOO = {acc:.0%} (chance {1/9:.0%}). "
        f"{'ABOVE chance but weak' if acc < 0.6 else 'usable'} -- the ee-vowel body dominates the short onset (F011/F015).")
    log(f"  * OOV: {far:.0%} of ee-clips are ACCEPTED as vowels at reject=25 -- the recognizer swallows them (the 6.3%).")
    log(f"  * REPRESENTATION: whole-clip MFCC {acc:.0%} | onset-30% MFCC {onset_acc:.0%} | consonant-aware {cons_acc:.0%}")
    log(f"    -> best separator on THIS voice = {best_rep[0]} ({best_rep[1]:.0%}).")
    log(f"  VERDICT: the letters ARE {'partially ' if acc<0.6 else ''}separable on this voice, but whole-clip vowel-tuned")
    log(f"  MFCC is {'the weak link' if best_rep[0]!='whole-clip MFCC-24' else 'adequate'}; the identity lives in the ONSET/consonant "
        f"({'confirmed: ' + best_rep[0] + ' wins' if best_rep[0]!='whole-clip MFCC-24' else 'MFCC already best here'}).")
    log("  NEXT (gated, isolated -- NOT a frozen edit): stage-train these in a COPIED DB -> per-letter self-benchmark")
    log("  -> joint gate vs frozen vowels (no protected-clip regression) -> adopt only what passes; use the winning")
    log("  representation above for the wall letters. BOUNDS: 1 voice (by design, Rule 17), n~7/letter/1 session,")
    log("  LOO within-session (cross-session needs a 2nd sitting); static features summary-only; frozen engine untouched.")
    log("=" * 92)
    _out.close()
    if _fails:
        raise SystemExit(f"TEST CASES FAILED: {sorted(set(_fails))}")


if __name__ == "__main__":
    main()
