#!/usr/bin/env python
r"""WHAT IS THE HIDDEN STATE?  -- identify exp09's abstract latent with PHYSICAL variables.

exp09 proved speech is an observable output of a finite-dim, time-evolving hidden state, but that state
was an ABSTRACT latent (PCA coords), defined only up to a coordinate rotation. This asks what it physically
IS -- and answers it by the property that DEFINES a state, not by assumption:
    the hidden state = a MINIMAL SUFFICIENT STATISTIC for the future (knowing it, the past adds nothing).

Method = parallel candidate VARIABLE-sets under three CONSTRAINTS:
  ORDER        : predict from position-only vs position+velocity. If velocity is needed, the state is
                 2nd-order (phase space) = the signature of an INERTIAL mechanical system (mass, F=ma).
  SUFFICIENCY  : does the candidate reach the full-observation-history prediction ceiling (Markov-closed)?
  MINIMALITY   : which variables are necessary (drop-one)? does SOURCE add to FILTER / are they separable?
Then IDENTIFY: regress exp09's abstract PCA latent onto physical variables (formants, F0, energy, +vel)
  cross-session -> R^2 = how much of the hidden state IS those physical variables.

Candidate state variables (per 10ms frame): FILTER = formants[F1,F2,F3] and LPC(12) (vocal-tract geometry/
resonances); SOURCE = [F0, log-energy] (glottal rate + loudness). Target to predict = next SPECTRAL frame
(model-neutral observation). Cross-session (train 105511 / test 122553; vowels a/e/i/o/u), leakage-free.
skill = 1 - MSE/MSE_memoryless.

Isolation: reads eval/v2_raw + frozen _analyze/SR READ-ONLY; writes only an E: log. ASCII console. FAST.
Run: ./.venv/Scripts/python.exe research/speech_physics/exp10_hidden_state.py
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
FLEN, HOP = 400, 160
TRAIN_SESS, TEST_SESS = "20260704-105511", "20260705-122553"
_out = open(ROOT / "logs" / "research-speech-physics-hiddenstate-20260709.log", "w",
            encoding="utf-8", buffering=1)


def log(*a):
    print(*a); print(*a, file=_out)


def frame_iter(sig):
    if sig.size < FLEN:
        sig = np.pad(sig, (0, FLEN - sig.size))
    for i in range(1 + (len(sig) - FLEN) // HOP):
        yield sig[i * HOP:i * HOP + FLEN].astype(np.float64)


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


def feats(sig):
    """Per-frame: spectral(32), formants(3), F0, log-energy, LPC(12). All aligned, same length."""
    spec, fmt, f0, en, lpc = [], [], [], [], []
    lo, hi = int(SR / 300), int(SR / 70)
    for w0 in frame_iter(sig):
        h = w0 * np.hamming(FLEN)
        P = np.abs(np.fft.rfft(h)) ** 2
        edges = np.linspace(0, len(P), 33).astype(int)
        spec.append([np.log(P[edges[j]:edges[j + 1]].mean() + 1e-9) for j in range(32)])
        en.append(np.log(np.mean(w0 ** 2) + 1e-12))
        # F0 via direct-lag autocorr on the frame
        ww = h - h.mean(); ac = np.array([np.dot(ww[:FLEN - L], ww[L:]) for L in range(lo, hi + 1)])
        f0.append(SR / (lo + int(np.argmax(ac))) if ac.size and ac.max() > 0 else np.nan)
        # LPC + formants (pre-emphasized)
        pe = np.append(w0[0], w0[1:] - 0.97 * w0[:-1]) * np.hamming(FLEN)
        r = autocorr(pe, 16); a = levinson(r, 16) if r[0] > 0 else np.zeros(17)
        lpc.append(levinson(autocorr(pe, 12), 12)[1:] if r[0] > 0 else np.zeros(12))
        fs = []
        for z in np.roots(a):
            if np.imag(z) <= 0.01:
                continue
            f = np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi)
            bw = -0.5 * (SR / np.pi) * np.log(np.abs(z) + 1e-12)
            if 90 < f < 4000 and bw < 500:
                fs.append(f)
        fs.sort(); fmt.append([fs[j] if j < len(fs) else np.nan for j in range(3)])
    d = {"spec": np.array(spec), "formant": np.array(fmt), "f0": np.array(f0)[:, None],
         "energy": np.array(en)[:, None], "lpc": np.array(lpc)}
    for key in ("formant", "f0"):                       # fill nans with column mean (static, no leak)
        A = d[key]
        for j in range(A.shape[1]):
            c = A[:, j]; m = np.nanmean(c) if not np.all(np.isnan(c)) else 0.0; c[np.isnan(c)] = m
    return d


def load(session):
    out = []
    for v in VOWELS:
        for p in sorted((ROOT / "eval" / "v2_raw" / v).glob(f"{v}_{session}_*.npy")):
            seg, pk, du, why = _analyze(np.load(p))
            if seg is None:
                continue
            f = feats(seg.astype(np.float64))
            if len(f["spec"]) > 4:
                out.append(f)
    return out


def with_vel(seq):
    v = np.vstack([seq[1:] - seq[:-1], np.zeros((1, seq.shape[1]))])
    return np.hstack([seq, v])


def ridge_skill(train, test, state_key, use_vel=False, hist=0):
    """Predict next spec frame from candidate state(t); state defined by builder below."""
    def build(f):
        if state_key == "histspec":
            S = f["spec"]
            H = [S]
            for k in range(1, hist + 1):
                H.append(np.vstack([np.zeros((k, S.shape[1])), S[:-k]]))
            return np.hstack(H)
        parts = {"formant": ["formant"], "lpc": ["lpc"], "source": ["f0", "energy"],
                 "artic": ["formant", "f0", "energy"], "articlpc": ["lpc", "f0", "energy"]}[state_key]
        S = np.hstack([f[p] for p in parts])
        return with_vel(S) if use_vel else S

    Xtr, Ytr = [], []
    for f in train:
        S = build(f); Y = f["spec"]
        Xtr.append(S[:-1]); Ytr.append(Y[1:])
    X = np.vstack(Xtr); Y = np.vstack(Ytr)
    mu_x = X.mean(0); sd_x = X.std(0) + 1e-9
    Xn = (X - mu_x) / sd_x; X1 = np.hstack([Xn, np.ones((len(Xn), 1))])
    lam = 1e-2 * np.trace(X1.T @ X1) / X1.shape[1]
    B = np.linalg.solve(X1.T @ X1 + lam * np.eye(X1.shape[1]), X1.T @ Y)
    ymu = Y.mean(0)
    sse = tot = 0.0
    for f in test:
        S = build(f); Yt = f["spec"]
        Sn = (S[:-1] - mu_x) / sd_x; P = np.hstack([Sn, np.ones((len(Sn), 1))]) @ B
        sse += np.sum((P - Yt[1:]) ** 2); tot += np.sum((Yt[1:] - ymu) ** 2)
    return 1 - sse / tot


def identify_latent(train, test, d=8):
    """Regress exp09-style abstract latent (PCA of spectrum) onto physical vars -> R^2 (cross-session)."""
    Str = np.vstack([f["spec"] for f in train]); mu = Str.mean(0)
    _, _, Vt = np.linalg.svd(Str - mu, full_matrices=False); V = Vt[:d]

    def phys(f, vel):
        S = np.hstack([f["formant"], f["f0"], f["energy"]])
        return with_vel(S) if vel else S

    def fit_eval(vel):
        Xtr = np.vstack([phys(f, vel) for f in train]); Ztr = (Str - mu) @ V.T
        mx = Xtr.mean(0); sx = Xtr.std(0) + 1e-9
        X1 = np.hstack([(Xtr - mx) / sx, np.ones((len(Xtr), 1))])
        lam = 1e-2 * np.trace(X1.T @ X1) / X1.shape[1]
        B = np.linalg.solve(X1.T @ X1 + lam * np.eye(X1.shape[1]), X1.T @ Ztr)
        Ste = np.vstack([f["spec"] for f in test]); Zte = (Ste - mu) @ V.T
        Xte = np.vstack([phys(f, vel) for f in test])
        Pe = np.hstack([(Xte - mx) / sx, np.ones((len(Xte), 1))]) @ B
        return 1 - np.sum((Pe - Zte) ** 2) / np.sum((Zte - Zte.mean(0)) ** 2)
    return fit_eval(False), fit_eval(True)


def main():
    train, test = load(TRAIN_SESS), load(TEST_SESS)
    log("=" * 90)
    log("WHAT IS THE HIDDEN STATE?  identify exp09's latent with physical variables (min sufficient stat).")
    log(f"cross-session train={TRAIN_SESS} ({len(train)}) test={TEST_SESS} ({len(test)}); vowels; "
        f"predict next spectral frame; skill=1-MSE/MSE_memoryless.")
    log("=" * 90)

    log("\nA. ORDER OF THE STATE (position-only vs position+velocity):")
    for key, lab in (("formant", "formants[F1-F3]"), ("lpc", "LPC(12) filter")):
        p = ridge_skill(train, test, key, use_vel=False)
        pv = ridge_skill(train, test, key, use_vel=True)
        log(f"   {lab:18} position {p:5.2f}   position+velocity {pv:5.2f}   (+{pv-p:.2f})")
    log("   => if position+velocity beats position, the state is 2nd-ORDER (phase space) = inertial (mass).")

    log("\nB. CONTENT & MINIMALITY (which variables; is source separable from filter?):")
    ceil = ridge_skill(train, test, "histspec", hist=2)
    rows = [("SOURCE [F0,energy]", "source"), ("FILTER formants", "formant"),
            ("FILTER LPC(12)", "lpc"), ("FILTER+SOURCE (formant+F0+E)", "artic"),
            ("FILTER+SOURCE (LPC+F0+E)", "articlpc")]
    for lab, key in rows:
        pv = ridge_skill(train, test, key, use_vel=True)
        log(f"   {lab:32} pos+vel {pv:5.2f}   ({pv/ceil*100:3.0f}% of history ceiling {ceil:.2f})")
    log("   => the MINIMAL variable-set that reaches the ceiling = the state; if FILTER+SOURCE > FILTER,")
    log("      the source (F0/loudness) is part of the state; compare to see if it is separable/additive.")

    log("\nC. SUFFICIENCY / MARKOV (does history beyond current frame keep helping?):")
    for h in (0, 1, 2):
        log(f"   full-spectrum history depth {h} (frames of past): skill {ridge_skill(train, test, 'histspec', hist=h):.2f}")
    log("   => if skill plateaus by depth 1, one frame(+velocity) is Markov-sufficient = a complete state.")

    log("\nD. IDENTIFY THE ABSTRACT LATENT (regress exp09 PCA hidden state onto physical vars, R^2):")
    r_pos, r_posvel = identify_latent(train, test, d=8)
    log(f"   physical {{formants,F0,energy}}            explain R^2 = {r_pos:.2f} of the 8-dim latent")
    log(f"   physical {{formants,F0,energy}} + velocity explain R^2 = {r_posvel:.2f} of the 8-dim latent")
    log("   => that fraction of the hidden state IS (a rotation of) those physical variables.")

    log("\n" + "=" * 90)
    log("READ THE NUMBERS. Provisional physical identity of the hidden state (to be judged by the table):")
    log(" the hidden state = the VOCAL-TRACT CONFIGURATION (resonances/geometry = the FILTER) plus, if A")
    log(" shows a velocity gain, its VELOCITY (a phase-space / position+momentum state = inertial mass),")
    log(" plus a SOURCE component (F0 + loudness) if B shows source adds to filter. Low-dimensional (exp09).")
    log(" Honest limits: 1 speaker, vowels (near-stationary -> velocity effects are small; transients")
    log(" untested), linear predictors, 10ms frames, formant/F0 tracking noise, cross-session n=%d/%d ->"
        % (len(train), len(test)))
    log(" directional. 'Identity' means the minimal-sufficient-statistic sense, not a claim of direct")
    log(" articulator measurement (that needs EMA/MRI).")
    log("=" * 90)
    _out.close()


if __name__ == "__main__":
    main()
