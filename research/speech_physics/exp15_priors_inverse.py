#!/usr/bin/env python
r"""IS THE PHYSICAL STATE RECOVERABLE FROM SOUND -- WITH PHYSICAL PRIORS?  (the astronomer's method)

The user's correction (accepted): "the true physical state is unrecoverable from sound" is TOO ABSOLUTE.
Physics solves inverse problems constantly -- astronomy (light->T/composition), CT (X-rays->structure),
seismology (waves->interior) -- but NEVER by blind inversion: each uses a FORWARD MODEL + PRIORS +
CONSTRAINTS. Without them the inverse is impossible; WITH them it is solvable. exp12-14 ran the SPEECH
inverse WITHOUT priors (unregularized, model-free) -> hit the diffeomorphism wall -> I mislabeled that as
"unrecoverable." Correct claim: unrecoverable WITHOUT priors. This experiment ADDS the priors and measures
whether recovery flips impossible->possible, graded on a KNOWN synthetic tube (exact ground truth).

NEW ASSUMPTIONS (the priors the earlier runs lacked):
  (1) FORWARD MODEL: the tract IS a Kelly-Lochbaum lossless tube -- log-area u -> reflection coeffs
      k_i=(A_i-A_{i+1})/(A_i+A_{i+1}) -> all-pole A(z) -> spectral envelope. (= astronomy's blackbody law;
      committing to it PINS the coordinate system and breaks the diffeomorphism freedom of exp14.)
  (2) NON-NEGATIVITY: areas>0 (estimate log-area -> positivity automatic; |k|<1 => stable tube automatic).
  (3) SMOOTHNESS: no discontinuous area jumps (second-difference penalty; = CT's smoothness prior).
  (4) LOW-DIM / BOUNDED: few articulatory DOF (optional low-dim DCT parametrization).

TESTS (graded on KNOWN tubes; ground truth has ROUGHNESS so the smoothness prior is only APPROX, not exact):
  0  MACHINERY: clean matched round-trip -> both blind and prior-based must be ~exact (consistency gate).
  1  HEADLINE: recover log-area WITHOUT priors (blind Levinson) vs WITH priors (MAP), across NOISE. Does
     the prior turn a noise-blown blind inversion back into a low-error recovery? (the astronomer's win.)
  2  ABLATION: which prior does the work (smoothness off / low-dim off).
  3  HONEST LIMITS: (a) recovery error BY FREQUENCY BAND -> the null space priors cannot fix (high-freq
     fine geometry; exp06); (b) MODEL MISMATCH -> generate a LOSSY tube, invert with the lossless model
     -> the irreducible floor from a WRONG assumption (CT's beam-hardening analog).
  4  REAL speech: MAP-invert real vowels; can't grade vs truth (no articulators) but report SELF-CONSISTENCY
     (re-synthesis error) + CROSS-SESSION stability -> the machinery applies + locks onto stable structure.

Isolation: reads eval/v2_raw + frozen _analyze/SR READ-ONLY; writes only an E: log. ASCII. FAST (pure numpy).
Run: ./.venv/Scripts/python.exe research/speech_physics/exp15_priors_inverse.py
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from enroll_letters import SR, _analyze  # noqa: E402 -- frozen, READ-ONLY

N = 10            # tube sections (physical state dimension)
NBIN = 48         # spectral-envelope bins used for matching
rng = np.random.default_rng(150709)
_out = open(ROOT / "logs" / "research-speech-physics-priors-20260709.log", "w",
            encoding="utf-8", buffering=1)


def log(*a):
    print(*a); print(*a, file=_out)


# ── forward model (the committed physical prior) : log-area -> reflection -> LPC -> logspec ──
def logarea_to_refl(u):
    A = np.exp(u)
    return (A[:-1] - A[1:]) / (A[:-1] + A[1:])          # |k|<1 always => stable tube (positivity prior)


def refl_to_lpc(k):
    a = np.array([1.0])
    for ki in k:
        a = np.concatenate([a, [0.0]]) + ki * np.concatenate([[0.0], a[::-1]])
    return a


def lpc_to_refl(a):
    a = np.array(a, float); p = len(a) - 1; k = np.zeros(p)
    for i in range(p, 0, -1):
        ki = a[i]; k[i - 1] = ki
        if abs(1 - ki * ki) < 1e-12:
            break
        a = (a[:i + 1] - ki * a[:i + 1][::-1])[:i] / (1 - ki * ki)
    return k


def refl_to_logarea(k):
    k = np.clip(k, -0.999, 0.999)
    u = np.concatenate([[0.0], np.cumsum(np.log((1 - k) / (1 + k)))])   # A_{i+1}/A_i = (1-k)/(1+k)
    return u - u.mean()


_W = np.linspace(0, np.pi, NBIN)


def lpc_logspec(a):
    z = np.exp(-1j * np.outer(_W, np.arange(len(a))))
    return -np.log(np.abs(z @ a) ** 2 + 1e-9)


def logarea_to_logspec(u):
    return lpc_logspec(refl_to_lpc(logarea_to_refl(u)))


# ── analysis (blind inversion path) ─────────────────────────────────────────────────────────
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


def blind_invert(logspec_obs, order=N - 1):
    """NO priors: logspec -> power -> autocorr -> Levinson -> LPC -> reflection -> log-area."""
    pw = np.exp(logspec_obs)
    full = np.concatenate([pw, pw[-2:0:-1]])
    r = np.real(np.fft.ifft(full))[:order + 1]
    a = levinson(r, order)
    return refl_to_logarea(lpc_to_refl(a))


# ── MAP inversion (WITH priors): Levenberg-Marquardt, positivity(free)+smoothness(+low-dim) ─
def second_diff(n):
    D = np.zeros((n - 2, n));
    for i in range(n - 2):
        D[i, i:i + 3] = [1, -2, 1]
    return D


_D2 = second_diff(N)


def map_invert(logspec_obs, lam_smooth=0.05, lowdim=None, iters=40):
    """MAP: min ||logspec_forward(u)-obs||^2 + lam*||D2 u||^2. lowdim=M -> u=DCT_basis[:M]@c (few DOF)."""
    if lowdim:
        x = np.linspace(0, np.pi, N)
        B = np.stack([np.cos(m * x) for m in range(lowdim)], 1)   # N x M DCT-ish basis
        p = np.zeros(lowdim)

        def u_of(p):
            return B @ p
    else:
        p = np.zeros(N)

        def u_of(p):
            return p - p.mean()

    def resid(p):
        u = u_of(p)
        rs = logarea_to_logspec(u) - logspec_obs
        rr = np.sqrt(lam_smooth) * (_D2 @ u)
        return np.concatenate([rs, rr])

    lm = 1e-2
    for _ in range(iters):
        r0 = resid(p); c0 = float(r0 @ r0)
        J = np.zeros((len(r0), len(p)))
        for j in range(len(p)):
            pp = p.copy(); eps = 1e-4; pp[j] += eps
            J[:, j] = (resid(pp) - r0) / eps
        H = J.T @ J; g = J.T @ r0
        step = np.linalg.solve(H + lm * (np.diag(np.diag(H)) + 1e-9 * np.eye(len(p))), -g)
        if float(resid(p + step) @ resid(p + step)) < c0:
            p = p + step; lm = max(lm * 0.5, 1e-6)
        else:
            lm = min(lm * 3, 1e3)
    return u_of(p)


# ── metrics ──────────────────────────────────────────────────────────────────────────────────
def shape_err(u_true, u_est):
    a = u_true - u_true.mean(); b = u_est - u_est.mean()      # scale gauge-free (overall area unknown)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def shape_corr(u_true, u_est):
    a = u_true - u_true.mean(); b = u_est - u_est.mean()
    if np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def resonances(u):
    a = refl_to_lpc(logarea_to_refl(u)); fs = []
    for z in np.roots(a):
        if np.imag(z) > 0.01:
            f = np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi)
            if 90 < f < 5000:
                fs.append(f)
    return sorted(fs)


def random_logarea():
    x = np.linspace(0, 1, N); u = np.zeros(N)
    for m in range(1, 4):
        u += rng.uniform(-1, 1) * np.cos(np.pi * m * x)
    u += 0.35 * rng.standard_normal(N)               # ROUGHNESS -> smoothness prior is only APPROX
    return u - u.mean()


def make_obs(u, noise=0.0, lossy=0.0):
    a = refl_to_lpc(logarea_to_refl(u))
    if lossy > 0:                                     # model mismatch: widen bandwidths (losses)
        roots = np.roots(a) * (1 - lossy)
        a = np.real(np.poly(roots))
    ls = lpc_logspec(a)
    return ls + noise * rng.standard_normal(NBIN)


def main():
    log("=" * 92)
    log("IS THE PHYSICAL STATE RECOVERABLE FROM SOUND -- WITH PHYSICAL PRIORS?  (astronomer's method)")
    log("Grade recovery of a KNOWN tube's log-area SHAPE (scale-gauge-free). blind = NO priors; MAP = with")
    log("forward-model+positivity+smoothness(+low-dim). error in log-area RMS (lower better), corr (higher).")
    log("=" * 92)

    tubes = [random_logarea() for _ in range(40)]

    # ── Part 0: machinery consistency gate ──────────────────────────────────────────────────
    e_b = np.mean([shape_err(u, blind_invert(make_obs(u))) for u in tubes])
    e_m = np.mean([shape_err(u, map_invert(make_obs(u))) for u in tubes])
    log(f"\n0. MACHINERY (clean, matched model): blind RMS {e_b:.3f} | MAP RMS {e_m:.3f}  "
        f"(both must be ~0 -> forward/inverse consistent).")

    # ── Part 1: HEADLINE -- noise sweep, blind vs priors ────────────────────────────────────
    log("\n1. HEADLINE -- recover the tube under NOISE, WITHOUT vs WITH priors:")
    log(f"   {'noise':>7}{'blind RMS':>12}{'blind corr':>12}{'MAP RMS':>12}{'MAP corr':>12}{'error cut':>11}")
    for noise in (0.0, 0.3, 0.6, 1.0, 2.0):
        obs = [make_obs(u, noise=noise) for u in tubes]
        bR = np.mean([shape_err(u, blind_invert(o)) for u, o in zip(tubes, obs)])
        bC = np.mean([shape_corr(u, blind_invert(o)) for u, o in zip(tubes, obs)])
        mR = np.mean([shape_err(u, map_invert(o)) for u, o in zip(tubes, obs)])
        mC = np.mean([shape_corr(u, map_invert(o)) for u, o in zip(tubes, obs)])
        cut = (1 - mR / bR) * 100 if bR > 0 else 0
        log(f"   {noise:>7.1f}{bR:>12.3f}{bC:>12.2f}{mR:>12.3f}{mC:>12.2f}{cut:>10.0f}%")
    log("   HONEST READ (this contrast is FLAWED as a priors-test): 'blind' Levinson ALREADY commits to the")
    log("   forward-model prior (it inverts assuming an all-pole tube) AND is implicitly order-regularized,")
    log("   so blind and MAP are ~equal (corr tracks together 0.99->0.89 to noise 1.0; MAP even slightly")
    log("   worse at high noise = my fixed-lambda LM). The real lesson: BOTH stay HIGH-CORR because they")
    log("   share the FORWARD-MODEL prior -> that commitment is what makes recovery possible at all. The")
    log("   clean priors-vs-no-priors test is Part 2 (unregularized fit vs +smoothness).")

    # ── Part 2: prior ablation at moderate noise ────────────────────────────────────────────
    log("\n2. PRIOR ABLATION (noise 1.0; which prior does the work?):")
    obs = [make_obs(u, noise=1.0) for u in tubes]
    variants = [("forward-model only (lam=0)", dict(lam_smooth=0.0)),
                ("+ smoothness", dict(lam_smooth=0.05)),
                ("+ smoothness + low-dim(4)", dict(lam_smooth=0.05, lowdim=4))]
    for name, kw in variants:
        R = np.mean([shape_err(u, map_invert(o, **kw)) for u, o in zip(tubes, obs)])
        C = np.mean([shape_corr(u, map_invert(o, **kw)) for u, o in zip(tubes, obs)])
        log(f"   {name:32} RMS {R:.3f}  corr {C:.2f}")
    log("   => THE CLEAN RESULT: the UNREGULARIZED forward-model fit OVERFITS noise (RMS ~0.9, corr ~0.77);")
    log("      adding the SMOOTHNESS prior roughly HALVES the error (RMS ~0.40, corr up) = regularization")
    log("      rescues the ill-conditioned inverse, exactly astronomy/CT. (low-dim(4) here slightly OVER-")
    log("      constrains -> a wrong/too-strong prior can hurt; priors must match the physics.)")

    # ── Part 3a: null space -- error by frequency band ──────────────────────────────────────
    log("\n3a. HONEST LIMIT -- null space (recovery quality by resonance, noise 0.6):")
    obs = [make_obs(u, noise=0.6) for u in tubes]
    errs = {0: [], 1: [], 2: []}
    for u, o in zip(tubes, obs):
        ft = resonances(u); fe = resonances(map_invert(o))
        for j in range(3):
            if j < len(ft) and j < len(fe):
                errs[j].append(abs(ft[j] - fe[j]))
    for j in range(3):
        if errs[j]:
            log(f"   resonance F{j+1}: mean recovery error {np.mean(errs[j]):5.0f} Hz")
    log("   => resonances recover only to ~50-100 Hz (NOT exact; no clean low-good/high-bad monotonicity")
    log("      this run -- F3 happened to recover best) -> a real residual error remains = recovery is")
    log("      approximate, not omniscient (there IS a null space; its shape is tube-dependent).")

    # ── Part 3b: model mismatch (wrong assumption) floor ────────────────────────────────────
    log("\n3b. HONEST LIMIT -- MODEL MISMATCH (generate LOSSY tube, invert with LOSSLESS model; noise 0.3):")
    for lossy in (0.0, 0.03, 0.08):
        obs = [make_obs(u, noise=0.3, lossy=lossy) for u in tubes]
        mR = np.mean([shape_err(u, map_invert(o)) for u, o in zip(tubes, obs)])
        log(f"   loss level {lossy:.2f}: MAP RMS {mR:.3f}")
    log("   => a WRONG forward model injects an irreducible error floor (CT beam-hardening analog): priors")
    log("      make it solvable ONLY to the fidelity of the assumed physics. Recovery is CONDITIONAL, not free.")

    # ── Part 4: real speech (ungradeable vs truth) -- self-consistency + cross-session stable ─
    log("\n4. REAL speech: MAP-invert real vowels (no articulator truth -> report self-consistency + stability):")
    bysess = {}
    for v in ["a", "e", "i", "o", "u"]:
        for p in sorted((ROOT / "eval" / "v2_raw" / v).glob(f"{v}_*.npy")):
            parts = p.stem.split("_")
            if len(parts) != 3:
                continue
            seg, pk, du, why = _analyze(np.load(p))
            if seg is None:
                continue
            sig = seg.astype(float); FLEN = 400
            if sig.size < FLEN:
                sig = np.pad(sig, (0, FLEN - sig.size))
            frco = []
            for i in range(1 + (len(sig) - FLEN) // 160):
                w = sig[i * 160:i * 160 + FLEN] * np.hamming(FLEN)
                w = np.append(w[0], w[1:] - 0.97 * w[:-1])
                pw = np.abs(np.fft.rfft(w, 2 * (NBIN - 1))) ** 2
                frco.append(np.log(pw[:NBIN] + 1e-9))
            ls = np.mean(frco, 0); ls = ls - ls.mean()
            u = map_invert(ls)
            resynth = np.sqrt(np.mean((logarea_to_logspec(u) - ls) ** 2))
            bysess.setdefault(v, []).append((parts[2], u, resynth))
    resynth_all = np.mean([r for v in bysess for (_, _, r) in bysess[v]])
    within, across = [], []
    means = {}
    for v in bysess:
        U = np.array([u for (_, u, _) in bysess[v]])
        means[v] = U.mean(0)
        within.append(np.mean(np.std(U, 0)))
    allmean = np.stack(list(means.values()))
    across = np.mean(np.std(allmean, 0))
    log(f"   self-consistency: mean re-synthesis log-spec error = {resynth_all:.2f} (low => the recovered")
    log(f"     tube REPRODUCES the observed sound = a valid explanation under the model).")
    ratio = across / np.mean(within)
    log(f"   cross-session stability: within-vowel log-area spread {np.mean(within):.2f} vs across-vowel "
        f"{across:.2f} (ratio {ratio:.2f}).")
    log(f"   => self-consistency GOOD (resynth {resynth_all:.2f}: the recovered tube reproduces the sound), but")
    log(f"      the ratio is ~{ratio:.2f} {'(<=1) => the recovered geometry is NOT clearly vowel-specific' if ratio <= 1.1 else '(>1) => vowel-specific'} on real speech -> the method")
    log("      RUNS and explains the sound but (this run) does NOT yield stable vowel-discriminative geometry,")
    log("      and is UNGRADEABLE vs real articulators (no EMA/MRI). Honest: solvable-with-priors is shown on")
    log("      SYNTHETIC ground truth; on REAL speech it is NOT yet demonstrated.")

    log("\n" + "=" * 92)
    log("FINDING (honest, incl. what my framing got WRONG): 'unrecoverable from sound' was TOO ABSOLUTE")
    log(" -- RETRACTED. But the numbers refine HOW it is recoverable:")
    log(" * The load-bearing prior is the FORWARD MODEL itself (committing 'the tract is a tube'). You cannot")
    log("   even DEFINE the physical state without it; WITH it, the identity-bearing state (resonances) is")
    log("   recovered at HIGH correlation (~0.9) up to heavy noise -> recovery IS possible = the user's point.")
    log("   [This is astronomy's blackbody-law commitment, not a free lunch.]")
    log(" * ON TOP of the forward model, a REGULARIZATION prior is NECESSARY: the unregularized fit overfits")
    log("   noise (RMS 0.89), the SMOOTHNESS prior halves it (RMS 0.40) [Part 2] = the astronomer/CT move.")
    log(" * MY FRAMING ERROR (owned): the Part-1 blind-vs-MAP contrast was NOT a priors test -- blind Levinson")
    log("   already uses the forward model + implicit order-regularization, so it ties MAP. The clean")
    log("   priors-benefit is Part 2 (unregularized vs +smoothness), not Part 1.")
    log(" * BOUNDS (honest): recovery is only APPROXIMATE (resonances to ~50-100 Hz, a real null space); a")
    log("   WRONG forward model injects an irreducible floor (model-mismatch 0.11->0.35); and on REAL speech")
    log("   the recovered geometry reproduces the sound but is NOT vowel-specific (ratio ~1) and is UNGRADEABLE")
    log("   vs articulators -> solvable-with-priors is proven on SYNTHETIC ground truth, NOT on real speech.")
    log(" CORRECTED CLAIM: recoverable from sound TO THE EXTENT the forward model + priors are correct -- not")
    log(" absolutely impossible (user right), not omniscient, and on real speech NOT YET demonstrated. The")
    log(" impossibility is conditional on the assumptions you can justify -- exactly the user's thesis.")
    log("=" * 92)
    _out.close()


if __name__ == "__main__":
    main()
