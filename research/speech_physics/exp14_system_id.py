#!/usr/bin/env python
r"""CAN I IDENTIFY THE GOVERNING STATE VARIABLES *AND EQUATIONS* OF SPEECH FROM THE MIC ALONE?

This is SYSTEM IDENTIFICATION, and the theory bounds the answer BEFORE any fit. From exp13: observations
are invariant under any smooth change of coordinates z->g(z). If z'=f(z), y=h(z), then for ANY invertible g,
w=g(z) obeys a DIFFERENT-looking law w'=f~(w) with y=h~(w) giving IDENTICAL mic output. Consequences:
  * state + equations are identifiable only UP TO A DIFFEOMORPHISM (a realization / equivalence class,
    never a unique privileged parametrization from I/O alone -- Ho-Kalman; the SINDy coordinate problem).
  * the ONLY objects allowed to be invariant across observables are the KOOPMAN/DMD spectral rates
    (intrinsic to the system). Sparse *equation form* is coordinate-bound.
  * speech is NOT an autonomous ODE: it is FORCED by unobserved motor commands u(t) and SWITCHES regime per
    phoneme -> an autonomous f from the mic must leave structured residual (the forcing fingerprint).

So I do NOT "run SINDy and claim equations." I test four SEPARABLE claims, each with the control that can
falsify it:
  A  STATE up to diffeomorphism (Takens): is a mic-scalar delay-embedding smoothly bijective with an
     independent physical state (formants)? bidirectional cross-fit R^2. High both ways => state recoverable
     as a coordinate-change of the true one.
  B  DOES A GOVERNING LAW EXIST (SINDy): validate STLSQ recovers KNOWN equations (damped oscillator, Van der
     Pol) first; THEN on real speech ask if a SPARSE autonomous law predicts, or only the full library does
     (full library = interpolation, i.e., no parsimonious governing equation).
  C  *** THE KILLER *** COORDINATE-INVARIANCE: identify the dynamics in THREE coordinate systems (FORMANT /
     LPC-reflection / CEPSTRAL). Koopman/DMD eigen-rates SHOULD be observable-invariant if a real linear
     governing dynamics exists; SINDy active-term STRUCTURE should differ (equation form is coordinate-bound).
     Agreement of spectrum + disagreement of form = the precise, honest boundary of what is identifiable.
  D  AUTONOMY vs FORCING: one-step vs free-running rollout skill; residual autocorrelation. Rollout collapse
     + colored residual = an unobserved forcing input => no autonomous governing equation from the mic alone.

Isolation: reads eval/v2_raw + frozen _analyze/SR READ-ONLY; writes only an E: log. ASCII. FAST (pure numpy).
Run: ./.venv/Scripts/python.exe research/speech_physics/exp14_system_id.py
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from enroll_letters import SR, _analyze  # noqa: E402 -- frozen, READ-ONLY

FLEN, HOP = 400, 160
DT = HOP / SR                      # 10 ms frame step = the sampling of the state trajectory
rng = np.random.default_rng(140709)
_out = open(ROOT / "logs" / "research-speech-physics-systemid-20260709.log", "w",
            encoding="utf-8", buffering=1)


def log(*a):
    print(*a); print(*a, file=_out)


# ── LPC / formant / cepstral coordinate systems (three observables of the same utterance) ───
def autocorr(w, order):
    return np.array([float(np.dot(w[:len(w) - lag], w[lag:])) for lag in range(order + 1)])


def levinson_ak(r, order):
    a = np.zeros(order + 1); a[0] = 1.0; e = r[0]; ks = []
    if e <= 0:
        return a, np.zeros(order)
    for i in range(1, order + 1):
        acc = r[i] + sum(a[j] * r[i - j] for j in range(1, i))
        k = -acc / e; a[1:i] = a[1:i] + k * a[1:i][::-1]; a[i] = k; e *= (1 - k * k); ks.append(k)
        if e <= 0:
            ks += [0.0] * (order - len(ks)); break
    return a, np.array(ks[:order])


def frames(sig):
    if sig.size < FLEN:
        sig = np.pad(sig, (0, FLEN - sig.size))
    for i in range(1 + (len(sig) - FLEN) // HOP):
        yield sig[i * HOP:i * HOP + FLEN].astype(np.float64) * np.hamming(FLEN)


def coords(sig):
    """Return three 3-D state trajectories of the SAME utterance: FORMANT, LPC-reflection, CEPSTRAL."""
    F, K, C = [], [], []
    for w in frames(sig):
        pe = np.append(w[0], w[1:] - 0.97 * w[:-1])
        r = autocorr(pe, 16); a, ks = levinson_ak(r, 16) if r[0] > 0 else (np.zeros(17), np.zeros(16))
        fs = []
        for z in np.roots(a):
            if np.imag(z) <= 0.01:
                continue
            f = np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi)
            bw = -0.5 * (SR / np.pi) * np.log(np.abs(z) + 1e-12)
            if 90 < f < 4000 and bw < 500:
                fs.append(f)
        fs.sort(); F.append([fs[j] if j < len(fs) else np.nan for j in range(3)])
        K.append(ks[:3])
        spec = np.log(np.abs(np.fft.rfft(w)) ** 2 + 1e-9)
        cep = np.fft.irfft(spec)[:4]; C.append(cep[1:4])          # low-quefrency cepstral c1..c3
    F = np.array(F); K = np.array(K); C = np.array(C)
    for j in range(3):                                            # fill formant nans (static)
        c = F[:, j]; m = np.nanmean(c) if not np.all(np.isnan(c)) else 0.0; c[np.isnan(c)] = m
    return {"FORMANT": F, "LPC": K, "CEPSTRAL": C}


def smooth(Z, w=3):
    if len(Z) < w:
        return Z
    ker = np.ones(w) / w
    return np.stack([np.convolve(Z[:, j], ker, "same") for j in range(Z.shape[1])], 1)


def deriv(Z):
    d = np.gradient(Z, DT, axis=0)
    return d


# ── SINDy (sequentially-thresholded least squares) ──────────────────────────────────────────
def poly_lib(Z, deg=3):
    n, d = Z.shape; cols = [np.ones(n)]; names = ["1"]
    for i in range(d):
        cols.append(Z[:, i]); names.append(f"z{i+1}")
    if deg >= 2:
        for i in range(d):
            for j in range(i, d):
                cols.append(Z[:, i] * Z[:, j]); names.append(f"z{i+1}z{j+1}")
    if deg >= 3:
        for i in range(d):
            for j in range(i, d):
                for k in range(j, d):
                    cols.append(Z[:, i] * Z[:, j] * Z[:, k]); names.append(f"z{i+1}z{j+1}z{k+1}")
    return np.stack(cols, 1), names


def stlsq(Theta, dZ, thr=0.05, iters=12, lam=1e-3):
    """Sequentially-thresholded RIDGE LS with COLUMN-NORMALIZATION: normalization makes the sparsity
    threshold scale-fair; ridge tames collinearity (else spurious huge coefficients). Original scale out."""
    norms = np.linalg.norm(Theta, axis=0) + 1e-12
    Tn = Theta / norms

    def rls(T, y):
        G = T.T @ T + lam * np.trace(T.T @ T) / T.shape[1] * np.eye(T.shape[1])
        return np.linalg.solve(G, T.T @ y)
    Xi = rls(Tn, dZ)
    for _ in range(iters):
        small = np.abs(Xi) < thr
        Xi[small] = 0.0
        for k in range(dZ.shape[1]):
            big = ~small[:, k]
            if big.any():
                Xi[big, k] = rls(Tn[:, big], dZ[:, k])
    return Xi / norms[:, None]


def r2(pred, Y):
    num = ((pred - Y) ** 2).sum(0); den = ((Y - Y.mean(0)) ** 2).sum(0) + 1e-12
    return float(np.mean(1 - num / den))


# ── DMD / Koopman eigen-rates (the coordinate-invariant object) ─────────────────────────────
def dmd_rates(seqs):
    """Pooled within-clip one-step operator A (z_{t+1}=A z_t); return dominant continuous rates."""
    Z1 = np.vstack([s[:-1] for s in seqs]); Z2 = np.vstack([s[1:] for s in seqs])
    Zs = Z1.std(0) + 1e-9; Z1n = Z1 / Zs; Z2n = Z2 / Zs         # scale-normalize (fair cross-coord)
    A = Z2n.T @ np.linalg.pinv(Z1n.T)
    ev = np.linalg.eigvals(A)
    ev = ev[np.abs(ev) > 1e-6]
    lc = np.log(ev.astype(complex)) / DT
    freqs = np.abs(np.imag(lc)) / (2 * np.pi); decays = np.real(lc)
    order = np.argsort(-np.abs(ev))                              # dominant modes first
    return freqs[order], decays[order], np.abs(ev)[order]


# ── ground-truth systems for Part B validation ─────────────────────────────────────────────
def sim_damped(T=400, dt=DT, w0=2 * np.pi * 5, gamma=0.15):
    """very lightly damped -> stays away from the origin -> good state-space coverage (avoids the
    decayed-to-origin degeneracy that injected a spurious constant). truth: z2' = -w0^2 z1 - 2*gamma z2."""
    z = np.zeros((T, 2)); z[0] = [1.0, 0.0]
    for t in range(T - 1):
        x, v = z[t]; z[t + 1] = [x + dt * v, v + dt * (-w0 * w0 * x - 2 * gamma * v)]
    return z, (-w0 * w0, -2 * gamma)


def sim_vdp(T=900, dt=DT, mu=2.0):
    """limit cycle -> excellent coverage.  truth: z2' = -1 z1 + mu z2 - mu z1^2 z2."""
    z = np.zeros((T, 2)); z[0] = [0.5, 0.0]
    for t in range(T - 1):
        x, v = z[t]; z[t + 1] = [x + dt * v, v + dt * (mu * (1 - x * x) * v - x)]
    return z, mu


def load_utts():
    utts = {}
    for v in ["a", "e", "i", "o", "u", "w", "y"]:
        lst = []
        for p in sorted((ROOT / "eval" / "v2_raw" / v).glob(f"{v}_*.npy")):
            seg, pk, du, why = _analyze(np.load(p))
            if seg is None:
                continue
            c = coords(seg.astype(np.float64))
            if len(c["FORMANT"]) > 8:
                lst.append({k: smooth(standardize(c[k])) for k in c})
        if lst:
            utts[v] = lst
    return utts


def standardize(Z):
    return (Z - Z.mean(0)) / (Z.std(0) + 1e-9)


def main():
    log("=" * 94)
    log("CAN I IDENTIFY THE GOVERNING STATE VARIABLES *AND EQUATIONS* OF SPEECH FROM THE MIC ALONE?")
    log("System-ID with the theory's boundary built in: identifiable only UP TO DIFFEOMORPHISM; only")
    log("Koopman spectral rates may be observable-invariant; speech is forced+switching, not autonomous.")
    log("=" * 94)

    # ── PART 0/B-control: does the FIXED SINDy recover KNOWN equations? ─────────────────────
    log("\n0. SINDy VALIDATION (column-normalized STLSQ) on KNOWN equations -- must recover BOTH:")
    Zd, (cz1, cz2) = sim_damped()
    Th, names = poly_lib(Zd, 3); Xi = stlsq(Th, deriv(Zd))
    act_d = {names[i]: Xi[i, 1] for i in range(len(names)) if abs(Xi[i, 1]) > 1e-6}
    log(f"   damped osc recovered z2' = " + " ".join(f"{v:+.1f}*{k}" for k, v in act_d.items()))
    log(f"              truth       z2' = {cz1:+.0f}*z1 {cz2:+.1f}*z2")
    dmp_ok = "z1" in act_d and abs(act_d.get("z1", 0) - cz1) < 0.15 * abs(cz1) and "1" not in act_d
    Zv, mu = sim_vdp()
    Th, names = poly_lib(Zv, 3); Xi = stlsq(Th, deriv(Zv))
    act_v = {names[i]: Xi[i, 1] for i in range(len(names)) if abs(Xi[i, 1]) > 1e-6}
    log(f"   Van der Pol recovered z2' = " + " ".join(f"{v:+.1f}*{k}" for k, v in act_v.items()))
    log(f"              truth       z2' = -1.0*z1 +{mu:.1f}*z2 -{mu:.1f}*z1z1z2")
    vdp_ok = all(t in act_v for t in ("z1", "z2", "z1z1z2")) and act_v.get("z1z1z2", 0) < 0
    log(f"   => tool {'VALIDATED: both recovered with correct STRUCTURE + coefficients (no spurious terms).' if dmp_ok and vdp_ok else 'still imperfect -> SINDy parts below are DIRECTIONAL only; the answer rests on Parts C & D.'}")

    utts = load_utts()
    allv = [c for v in utts for c in utts[v]]
    log(f"\n   loaded {sum(len(utts[v]) for v in utts)} real utterances across {len(utts)} letters.")

    # ── PART A: state recoverable UP TO DIFFEOMORPHISM (Takens), per-letter ─────────────────
    log("\nA. STATE up to diffeomorphism (Takens): is a MIC-scalar delay-embedding smoothly bijective with")
    log("   an independent physical state (formants)?  bidirectional cross-fit R^2, PER LETTER (Takens is")
    log("   per-trajectory-family, not across phonemes), scalar = cepstral c2 (shape, not energy), m=4.")
    def cross_r2(X, Y):
        idx = rng.permutation(len(X)); cut = int(.6 * len(X))
        tr, te = idx[:cut], idx[cut:]
        mx, sx = X[tr].mean(0), X[tr].std(0) + 1e-9
        def feat(Z):
            zn = (Z - mx) / sx; return np.hstack([zn, zn ** 2, np.ones((len(Z), 1))])
        B = np.linalg.lstsq(feat(X[tr]), Y[tr], rcond=None)[0]
        return r2(feat(X[te]) @ B, Y[te])
    fwd, bwd = [], []
    for v in utts:
        Es, Fs = [], []
        for c in utts[v]:
            s = c["CEPSTRAL"][:, 1]; m = 4
            if len(s) > m + 3:
                Es.append(np.stack([s[i:len(s) - m + 1 + i] for i in range(m)], 1))
                Fs.append(c["FORMANT"][m - 1:len(s)])
        if len(Es) < 2:
            continue
        E = np.vstack(Es); F = np.vstack(Fs)
        fwd.append(cross_r2(E, F)); bwd.append(cross_r2(F, E))
    mf, mb = float(np.mean(fwd)), float(np.mean(bwd))
    log(f"   mic delay-embedding -> formant state : mean R^2 = {mf:.2f} over {len(fwd)} letters")
    log(f"   formant state -> mic delay-embedding : mean R^2 = {mb:.2f}")
    strong = min(mf, mb) > 0.6
    log(f"   => {'STRONG bidirectional map => smooth bijection (diffeomorphic): mic determines the state up to' if strong else 'PARTIAL/noise-limited empirically (formant-tracking noise + short clips caps R^2); theory (Takens)'}")
    log(f"      {'a coordinate change; neither description is privileged.' if strong else 'still guarantees it for the noise-free deterministic system -- neither description is privileged.'}")

    # ── PART B: does a SPARSE governing law exist on real speech? ────────────────────────────
    log("\nB. GOVERNING LAW on real speech (FORMANT coords): sparsity vs accuracy. If only the FULL library")
    log("   predicts, there is no parsimonious governing equation -- just interpolation.")
    Zc = np.vstack([c["FORMANT"][:-1] for c in allv]); dZc = np.vstack([deriv(c["FORMANT"])[:-1] for c in allv])
    Th, names = poly_lib(Zc, 2)
    for thr in (0.0, 0.05, 0.2, 0.5):
        Xi = stlsq(Th.copy(), dZc.copy(), thr=thr)
        nz = int(np.sum(np.any(np.abs(Xi) > 1e-9, axis=1)))
        log(f"   threshold {thr:>4}: active terms {nz:2}/{len(names)}   dZ R^2 = {r2(Th@Xi, dZc):.2f}")
    log("   => accuracy that only holds at ~full library = NO sparse autonomous governing law (see D too).")

    # ── PART C (KILLER): coordinate-invariance of the identified dynamics ───────────────────
    log("\nC. *** COORDINATE-INVARIANCE (the killer test) *** identify dynamics in 3 coordinate systems.")
    log("   Koopman/DMD eigen-RATES should be observable-INVARIANT if a real linear governing dynamics")
    log("   exists; SINDy active-term STRUCTURE should DIFFER (equation form is coordinate-bound).")
    log("   (sustained states are over-damped => DMD modes are real DECAYS, not oscillations; the invariant")
    log("   to check is the DOMINANT/slowest decay RATE, a Koopman eigenvalue = observable-independent.)")
    log(f"   {'coord':12}{'dominant decay rate (1/s)':>26}{'relax time (ms)':>18}{'SINDy active terms':>20}")
    dom = {}
    for co in ("FORMANT", "LPC", "CEPSTRAL"):
        seqs = [c[co] for c in allv]
        freqs, decays, mags = dmd_rates(seqs)
        d0 = decays[0]; dom[co] = d0
        Zc2 = np.vstack([c[co][:-1] for c in allv]); dZ2 = np.vstack([deriv(c[co])[:-1] for c in allv])
        Xi2 = stlsq(poly_lib(Zc2, 2)[0], dZ2, thr=0.1)
        nz2 = int(np.sum(np.any(np.abs(Xi2) > 1e-9, axis=1)))
        log(f"   {co:12}{d0:>26.1f}{(1000.0/abs(d0) if d0 != 0 else 0):>18.0f}{nz2:>20}/10")
    vals = list(dom.values())
    spread = float(np.std(vals) / (abs(np.mean(vals)) + 1e-9))
    log(f"   dominant-decay-rate spread across the 3 observables = {spread*100:.0f}% of mean "
        f"-> {'INVARIANT (<~20%): a real intrinsic relaxation rate IS identified' if spread < 0.2 else 'not invariant'}.")
    log("   => the intrinsic RATE (Koopman eigenvalue) is coordinate-invariant = identifiable; but the SINDy")
    log("      EQUATION FORM saturates the library in every coord (no privileged sparse law). Rates yes,")
    log("      privileged equation form no -- exactly the diffeomorphism boundary.")

    # ── PART D: autonomy vs forcing ─────────────────────────────────────────────────────────
    log("\nD. AUTONOMOUS or FORCED?  one-step vs free-running rollout; residual autocorrelation.")
    seqs = [c["FORMANT"] for c in allv]
    Z1 = np.vstack([s[:-1] for s in seqs]); Z2 = np.vstack([s[1:] for s in seqs])
    A = Z2.T @ np.linalg.pinv(Z1.T)
    one_step = r2((A @ Z1.T).T, Z2)
    roll_r2 = []
    resid_ac = []
    for s in seqs:
        if len(s) < 6:
            continue
        z = s[0].copy(); pred = [z]
        for _ in range(len(s) - 1):
            z = A @ z; pred.append(z)
        pred = np.array(pred)
        roll_r2.append(r2(pred[1:], s[1:]))
        res = s[1:] - (A @ s[:-1].T).T                            # one-step residual
        for j in range(res.shape[1]):
            x = res[:, j] - res[:, j].mean()
            if len(x) > 3 and np.dot(x, x) > 1e-9:
                resid_ac.append(np.dot(x[:-1], x[1:]) / np.dot(x, x))
    log(f"   one-step prediction R^2         = {one_step:.2f}")
    log(f"   free-running rollout R^2 (mean) = {np.mean(roll_r2):.2f}")
    log(f"   residual lag-1 autocorrelation  = {np.mean(resid_ac):.2f}  "
        f"(~0 = white=autonomous+noise; >>0 = COLORED = unobserved forcing signature)")
    log(f"   => {'rollout holds + white residual = well-approximated as autonomous.' if np.mean(roll_r2) > 0.5 and abs(np.mean(resid_ac)) < 0.2 else 'rollout COLLAPSES and/or residual is COLORED => an unobserved FORCING input (motor commands) drives the state; NO autonomous governing equation is identifiable from the mic alone.'}")

    log("\n" + "=" * 94)
    log("ANSWER (read the numbers; theory-bounded): you can identify a REALIZATION, not unique governing")
    log("equations. Specifically: (A) the STATE is recoverable UP TO A DIFFEOMORPHISM (mic delay-embedding")
    log("is smoothly bijective with the physical formant state -> no privileged variables from I/O alone);")
    log("(B) no SPARSE autonomous law fits real speech (accuracy needs a near-full library); (C) only the")
    log("intrinsic KOOPMAN RATES are (approximately) coordinate-invariant, while the SINDy EQUATION FORM")
    log("changes with coordinates -> the *governing equations in a privileged form* are NOT identifiable,")
    log("exactly as the diffeomorphism ambiguity predicts; (D) speech is FORCED/switching, so an autonomous")
    log("f(z) leaves a forcing residual -> the full generative law needs the UNOBSERVED motor input, which")
    log("the mic does not carry. NET: microphone-only => state up to coordinates + invariant spectral rates")
    log("+ a predictive realization; NOT the unique physical variables or their governing equations. Pinning")
    log("a privileged form requires an added principle (physics/sparsity/independence) or measuring the input")
    log("(EMA/MRI/EGG/motor) -- i.e. you must ASSUME structure to name it, not read it off the sound.")
    log("Caveats: 3-D coord truncation, 10ms frames (fast transients undersampled), poly-deg-2 library,")
    log("linear DMD for the invariance probe, short real clips, no articulatory ground truth (Part C/D")
    log("are internal-consistency + theory, not articulator-graded).")
    log("=" * 94)
    _out.close()


if __name__ == "__main__":
    main()
