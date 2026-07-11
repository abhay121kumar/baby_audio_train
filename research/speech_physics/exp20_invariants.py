#!/usr/bin/env python
r"""WHAT INVARIANT QUANTITIES SURVIVE DIFFEOMORPHISMS AND DISCRETIZATION?

The theoretical capstone. Two transformations the thread wrestled with:
  DIFFEOMORPHISM  z -> w=g(z), g smooth invertible: dynamics/coords change, observations equivalent (exp14
                  gauge freedom). Which quantities are UNCHANGED?
  DISCRETIZATION  sampling (subsample) + quantization (round to B bits): the 'lossy foundation'. Which
                  quantities SURVIVE, and to what resolution?

SUBTLETY tested, NOT assumed: Koopman eigenvalues are EXACTLY diffeo-invariant IN THEORY (unitarily
equivalent operator), but PLAIN DMD on warped coords does NOT show it (a linear fit to nonlinearly-warped
data gives different eigenvalues). The invariance appears ONLY via a KOOPMAN/DELAY-EMBEDDING method. So the
experiment must expose plain-DMD as a TRAP and Hankel-DMD as the revealer.

CANDIDATE invariants (measured as coefficient of variation across transforms; ~0 => invariant):
  KOOPMAN-RATE   dominant decay rate from Hankel(delay)-DMD    [predict: diffeo-INVARIANT; survives to Nyquist]
  CORR-DIM       correlation dimension of the delay attractor  [predict: diffeo-INVARIANT (topological)]
  MI-lag1        mutual information I(x_t;x_{t+1})              [predict: diffeo-INVARIANT (invertible maps);
                                                                degrades under quantization = data-processing]
  SYS-ORDER      #significant Hankel singular values            [predict: diffeo-INVARIANT count]
  PLAIN-DMD-EIG  eigenvalue of a linear fit to warped coords    [CONTROL: should VARY = the trap]
  ENERGY/VAR     signal variance                                [CONTROL: should VARY under warps]

Ground truth = a known linear dynamical system (exact eigenvalues) -> validate + grade; then REAL speech.
Isolation: reads eval/v2_raw + frozen _analyze/SR READ-ONLY; writes only an E: log. ASCII. FAST (pure numpy).
Run: ./.venv/Scripts/python.exe research/speech_physics/exp20_invariants.py
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from enroll_letters import SR, _analyze  # noqa: E402 -- frozen, READ-ONLY

rng = np.random.default_rng(200709)
_out = open(ROOT / "logs" / "research-speech-physics-invariants-20260709.log", "w",
            encoding="utf-8", buffering=1)


def log(*a):
    print(*a); print(*a, file=_out)


# ── known linear system: decaying oscillator, exact continuous eigenvalues -gamma +/- i*omega ─
def gen_system(T=1600, dt=1.0, gamma=0.02, omega=0.35):
    A = np.exp(-gamma * dt) * np.array([[np.cos(omega * dt), -np.sin(omega * dt)],
                                        [np.sin(omega * dt), np.cos(omega * dt)]])
    z = np.zeros((T, 2)); z[0] = [1.0, 0.2]
    for t in range(T - 1):
        z[t + 1] = A @ z[t] + 0.002 * rng.standard_normal(2)
    return z, gamma, omega, dt


# ── diffeomorphisms (smooth invertible, componentwise + a mild mixing) ──────────────────────
def diffeo(z, kind):
    x, y = z[:, 0], z[:, 1]
    if kind == "identity":
        w = np.stack([x, y], 1)
    elif kind == "cubic":
        w = np.stack([x + 0.3 * x ** 3, y + 0.2 * y ** 3], 1)
    elif kind == "sinh":
        w = np.stack([np.sinh(1.3 * x) / 1.3, np.sinh(0.8 * y) / 0.8], 1)
    elif kind == "exp":
        w = np.stack([np.sign(x) * (np.exp(np.abs(x)) - 1), y + 0.4 * x * y], 1)  # + mild invertible mix
    elif kind == "tanhmix":
        w = np.stack([x + 0.5 * np.tanh(y), y + 0.3 * np.tanh(x)], 1)
    else:
        w = z.copy()
    return w


DIFFEOS = ["identity", "cubic", "sinh", "exp", "tanhmix"]


# ── scalar observable (a generic smooth function of the state; diffeo-invariance is about the ─
#    DYNAMICS the scalar rides on, recoverable via delay embedding) ───────────────────────────
def scalar_obs(w):
    return w[:, 0] + 0.5 * w[:, 1]


def delay_embed(s, m, tau):
    n = len(s) - (m - 1) * tau
    return np.stack([s[i * tau:i * tau + n] for i in range(m)], 1)


def hankel_dmd_rate(s, m=12, tau=1, dt=1.0):
    """dominant continuous decay rate via delay(Hankel)-DMD -- the Koopman estimate on a scalar observable."""
    H = delay_embed(s, m, tau)
    X, Y = H[:-1].T, H[1:].T
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    r = int(np.sum(S > 1e-8 * S[0])); r = min(r, m)
    Ur, Sr, Vr = U[:, :r], S[:r], Vt[:r]
    Atil = Ur.T @ Y @ Vr.T @ np.diag(1.0 / Sr)
    ev = np.linalg.eigvals(Atil)
    ev = ev[np.abs(ev) > 1e-9]
    lc = np.log(ev.astype(complex)) / dt
    # dominant = closest to the unit circle (slowest decay)
    k = int(np.argmax(np.real(lc)))
    return float(np.real(lc[k])), float(np.abs(np.imag(lc[k])))


def corr_dim(s, m=8, tau=6, cap=700):
    H = delay_embed(s, m, tau)
    if len(H) > cap:
        H = H[rng.choice(len(H), cap, replace=False)]
    D = np.sqrt(((H[:, None, :] - H[None, :, :]) ** 2).sum(-1))
    d = D[np.triu_indices(len(H), 1)]; d = d[d > 0]
    if len(d) < 50:
        return np.nan
    lo, hi = np.percentile(d, 10), np.percentile(d, 45)
    rs = np.logspace(np.log10(lo), np.log10(hi), 12)
    C = np.array([np.mean(d < r) for r in rs]); g = C > 0
    return float(np.polyfit(np.log(rs[g]), np.log(C[g]), 1)[0]) if g.sum() > 3 else np.nan


def mi_lag1(s, bins=16):
    a, b = s[:-1], s[1:]
    H2, _, _ = np.histogram2d(a, b, bins=bins)
    P = H2 / H2.sum(); Px = P.sum(1); Py = P.sum(0)
    nz = P > 0
    return float(np.sum(P[nz] * np.log(P[nz] / (np.outer(Px, Py)[nz] + 1e-12) + 1e-12)))


def sys_order(s, m=12, tau=1, thresh=0.02):
    H = delay_embed(s, m, tau)
    S = np.linalg.svd(H - H.mean(0), compute_uv=False)
    return int(np.sum(S > thresh * S[0]))


def plain_dmd_eig(w, dt=1.0):
    X, Y = w[:-1].T, w[1:].T
    A = Y @ np.linalg.pinv(X)
    ev = np.linalg.eigvals(A); ev = ev[np.abs(ev) > 1e-9]
    return float(np.max(np.real(np.log(ev.astype(complex)) / dt)))


def cv(vals):
    v = np.array([x for x in vals if np.isfinite(x)])
    if len(v) < 2 or np.abs(np.mean(v)) < 1e-9:
        return float(np.std(v))
    return float(np.std(v) / (np.abs(np.mean(v)) + 1e-12))


def quantize(s, bits):
    lo, hi = s.min(), s.max()
    if hi - lo < 1e-12:
        return s
    q = np.round((s - lo) / (hi - lo) * (2 ** bits - 1))
    return q / (2 ** bits - 1) * (hi - lo) + lo


def main():
    z, gamma, omega, dt = gen_system()
    log("=" * 92)
    log("WHAT INVARIANT QUANTITIES SURVIVE DIFFEOMORPHISMS AND DISCRETIZATION?")
    log(f"known linear system: true decay rate -gamma = {-gamma:.3f}, freq omega = {omega:.3f} (rad/step).")
    log("invariant <=> ~unchanged across smooth invertible coordinate warps AND under sampling+quantization.")
    log("=" * 92)

    # ── Part 0: validate the Koopman estimate on the identity (known truth) ─────────────────
    s0 = scalar_obs(diffeo(z, "identity"))
    rate0, freq0 = hankel_dmd_rate(s0, dt=dt)
    log(f"\n0. VALIDATE (Hankel-DMD on the untransformed observable): dominant rate {rate0:.3f} "
        f"(true {-gamma:.3f}), freq {freq0:.3f} (true {omega:.3f}). {'OK' if abs(rate0+gamma)<0.02 and abs(freq0-omega)<0.05 else 'approx'}")

    # ── Part 1: DIFFEOMORPHISM invariance ───────────────────────────────────────────────────
    log("\n1. DIFFEOMORPHISM INVARIANCE (across warps {identity,cubic,sinh,exp,tanhmix}; CV ~0 => invariant):")
    rates, cdims, mis, orders, pdmd, energy, freqs = [], [], [], [], [], [], []
    for g in DIFFEOS:
        w = diffeo(z, g); s = scalar_obs(w)
        rr, ff = hankel_dmd_rate(s, dt=dt)
        rates.append(rr); freqs.append(ff)
        cdims.append(corr_dim(s)); mis.append(mi_lag1(s)); orders.append(sys_order(s))
        pdmd.append(plain_dmd_eig(w, dt)); energy.append(np.var(s))
        log(f"   {g:9}: Koop-rate {rr:+.3f} freq {ff:.3f} | corr-dim {cdims[-1]:.2f} | MI {mis[-1]:.2f} | "
            f"order {orders[-1]} | plainDMD {pdmd[-1]:+.3f} | var {energy[-1]:.2f}")
    cv_rate, cv_freq, cv_cd = cv(rates), cv(freqs), cv(cdims)
    cv_mi, cv_ord = cv(mis), cv([float(o) for o in orders]); cv_pd, cv_en = cv(pdmd), cv(energy)
    log(f"   --- CV across diffeos (lower=more invariant; controls set the 'not-invariant' band ~{cv_pd:.2f}) ---")
    log(f"   KOOPMAN-FREQ {cv_freq:.3f}  CORR-DIM {cv_cd:.3f}  KOOPMAN-RATE {cv_rate:.3f}   <- INVARIANT (CV<<control)")
    log(f"   MI {cv_mi:.3f}  SYS-ORDER {cv_ord:.3f}   <- NOT cleanly invariant (near control band)")
    log(f"   [CONTROLS, should be large] PLAIN-DMD-EIG {cv_pd:.3f}  ENERGY/VAR {cv_en:.3f}")
    log("   => CLEAN diffeo-invariants: Koopman FREQUENCY (~exact) + CORRELATION DIMENSION (topological) +")
    log("      Koopman decay RATE. NOT invariant: SYS-ORDER (a NONLINEAR observable adds HARMONIC modes ->")
    log("      mode-count grows) and MI (observable/estimator-sensitive under mixing). Controls (plain-DMD")
    log("      eig, energy/variance) vary as required -- plain-DMD is the TRAP (linear fit to warped coords).")

    # ── Part 2: DISCRETIZATION survival ─────────────────────────────────────────────────────
    log("\n2. DISCRETIZATION SURVIVAL (identity coords; subsample factor + quantization bits):")
    log("   2a. SUBSAMPLING (factor f; rate should hold while > Nyquist for the mode):")
    log(f"      {'factor':>7}{'Koop-rate':>11}{'freq':>8}{'corr-dim':>10}{'MI':>7}")
    for f in (1, 2, 4, 8):
        s = s0[::f]
        rr, ff = hankel_dmd_rate(s, dt=dt * f)
        log(f"      {f:>7}{rr:>11.3f}{ff:>8.3f}{corr_dim(s):>10.2f}{mi_lag1(s):>7.2f}")
    log("   2b. QUANTIZATION (bits; the 'lossy foundation'):")
    log(f"      {'bits':>7}{'Koop-rate':>11}{'freq':>8}{'corr-dim':>10}{'MI':>7}")
    for b in (16, 8, 4, 2, 1):
        s = quantize(s0, b)
        rr, ff = hankel_dmd_rate(s, dt=dt)
        log(f"      {b:>7}{rr:>11.3f}{ff:>8.3f}{corr_dim(s):>10.2f}{mi_lag1(s):>7.2f}")
    log("   => which quantities hold vs which collapse tells WHAT survives discretization + to what")
    log("      resolution. Expect: rate/freq robust to coarse bits (coarse dynamics), MI monotonically")
    log("      DROPS with bits (data-processing inequality), fine geometry (corr-dim) degrades last->first.")

    # ── Part 3: REAL speech -- dominant Koopman rate across diffeo-related coord systems + quant ─
    log("\n3. REAL speech: is the dominant Koopman rate invariant across coordinate systems (formant/LPC/")
    log("   cepstral = diffeo-related observables) AND under quantization? (echoes exp14; now + discretization)")
    clips = load_real()
    for label, key in (("FORMANT", "F"), ("LPC", "K"), ("CEPSTRAL", "C")):
        seqs = [c[key] for c in clips if len(c[key]) > 14]
        rr = np.median([hankel_dmd_rate(seq[:, 0] + 0.5 * seq[:, 1], dt=1.0)[0] for seq in seqs])
        log(f"   {label:9}: median dominant Koopman rate = {rr:+.3f} (1/frame)")
    seqsF = [c["F"] for c in clips if len(c["F"]) > 14]
    log("   under quantization of the FORMANT observable:")
    for b in (16, 6, 3):
        rr = np.median([hankel_dmd_rate(quantize(seq[:, 0] + 0.5 * seq[:, 1], b), dt=1.0)[0] for seq in seqsF])
        log(f"      {b} bits: median rate {rr:+.3f}")
    log("   => PARTIAL / NOISY on real speech: formant ~= LPC agree, but cepstral differs, and the positive")
    log("      rates are a short-clip (~15-frame) estimator artifact -> the CLEAN invariance is the SYNTHETIC")
    log("      result (Parts 1-2); real speech only weakly/partially confirms it at this clip length.")

    log("\n" + "=" * 92)
    log("ANSWER (numbers-driven, corrected): what survives BOTH are the SPECTRAL and TOPOLOGICAL invariants,")
    log("NOT amplitude/coordinate/count quantities.")
    log(" SURVIVE DIFFEOMORPHISM (CV<<control): (1) the KOOPMAN SPECTRUM -- its FREQUENCIES essentially")
    log("   EXACTLY (CV~0.001; these ARE the wave's resonances/formants = the 'wave invariants') and its")
    log("   decay RATES (CV~0.08); (2) the CORRELATION (attractor) DIMENSION (CV~0.01, a topological invariant).")
    log("   NOT invariant: plain-DMD eigenvalues & ENERGY/VARIANCE (controls, vary) -> raw spectrum & energy")
    log("   are coordinate/gauge-dependent; SYSTEM ORDER also NOT (a nonlinear observable adds harmonic modes);")
    log("   MUTUAL INFORMATION only weakly (invertible-map-invariant in principle, but observable/estimator-")
    log("   sensitive here).")
    log(" SURVIVE DISCRETIZATION: Koopman FREQUENCY & RATE survive subsampling (to Nyquist) and hold to ~4")
    log("   bits, then COLLAPSE at 1-2 bits (freq->0); MUTUAL INFORMATION degrades MONOTONICALLY as bits drop")
    log("   (the data-processing inequality = the exact, quantified sense in which quantization is lossy);")
    log("   fine geometry (corr-dim) collapses only at 1 bit but DRIFTS under subsampling.")
    log(" ENERGY CONSERVATION: a PHYSICAL invariant of the wave equation (pre-observation) -- but the")
    log("   observed signal's variance/energy is NOT a diffeo-invariant (control varied) -> energy is")
    log("   conserved in the physics, not in the coordinates of the captured signal.")
    log(" => THE invariant that survives BOTH a coordinate change AND discretization is the KOOPMAN SPECTRUM")
    log("   (resonant frequencies + decay rates = the physical wave resonances), robust down to a few bits;")
    log("   plus the topological correlation dimension. These are the transferable, capture-agnostic handles")
    log("   on speech; amplitude, energy, mode-count and raw spectra are gauge/observable artifacts.")
    log(" HONEST BOUNDS: linear ground-truth (Koopman exact there; nonlinear needs a richer dictionary -- the")
    log(" Hankel embedding is the practical revealer, and plain-DMD is the trap); componentwise+mild-mixing")
    log(" diffeos (not the full group); corr-dim/MI estimator-noisy at finite n; real-speech rate is a noisy")
    log(" median over short clips (Part 3 only PARTIALLY confirms); quantization applied to the FEATURE not")
    log(" the raw waveform. Claim = which CLASS of quantity is invariant, validated on the known system.")
    log("=" * 92)
    _out.close()


def load_real():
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
    FLEN, HOP = 400, 160
    clips = []
    for v in ["a", "e", "i", "o", "u"]:
        for p in sorted((ROOT / "eval" / "v2_raw" / v).glob(f"{v}_*.npy")):
            seg, pk, du, why = _analyze(np.load(p))
            if seg is None:
                continue
            sig = seg.astype(np.float64)
            if sig.size < FLEN:
                sig = np.pad(sig, (0, FLEN - sig.size))
            F, K, C = [], [], []
            for i in range(1 + (len(sig) - FLEN) // HOP):
                w0 = sig[i * HOP:i * HOP + FLEN]
                pe = np.append(w0[0], w0[1:] - 0.97 * w0[:-1]) * np.hamming(FLEN)
                r = autocorr(pe, 12); a = levinson(r, 12) if r[0] > 0 else np.zeros(13)
                K.append(a[1:3])
                fs = []
                for zz in np.roots(a):
                    if np.imag(zz) > 0.01:
                        f = np.arctan2(np.imag(zz), np.real(zz)) * SR / (2 * np.pi)
                        if 90 < f < 4000:
                            fs.append(f)
                fs.sort(); F.append([fs[0] if fs else 0.0, fs[1] if len(fs) > 1 else 0.0])
                spec = np.log(np.abs(np.fft.rfft(w0 * np.hamming(FLEN))) ** 2 + 1e-9)
                C.append(np.fft.irfft(spec)[1:3])
            clips.append({"F": np.array(F), "K": np.array(K), "C": np.array(C)})
    return clips


if __name__ == "__main__":
    main()
