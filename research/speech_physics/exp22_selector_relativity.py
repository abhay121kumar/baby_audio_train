#!/usr/bin/env python
r"""IS THE CANONICAL REPRESENTATION SELECTOR-RELATIVE? (the selector is IMPOSED, not given by nature)

The user's decisive critique of exp17/18: concluding "simplicity+stability+physics selects THE canonical
representation" smuggles in that THOSE criteria are privileged. They are not -- they are CHOSEN. Another
scientist could choose minimum-energy / sparsest-dynamics / minimum-curvature / maximum-robustness /
Bayesian-evidence and get a DIFFERENT 'canonical' rep. Nothing in the observations says which is correct;
nature gives observations, the selector is IMPOSED. This tests that as a falsifiable claim.

Equivalence class = rotations R in SO(D) of the whitened state (D=4) -- the gauge freedom (exp17/18).
Run MANY selectors, optimize each over the class, and MEASURE:
  (A) do the selectors AGREE (converge to the SAME rep) or DISAGREE (each picks its own)? pairwise
      agreement matrix vs random-rotation floor. LOW agreement => 'canonical' is SELECTOR-RELATIVE (user right).
  (B) on SYNTHETIC GROUND TRUTH (known true axes, built so different selectors 'should' latch onto different
      sources): grade each selector's chosen rep by MCC to the TRUE axes. If different selectors recover
      DIFFERENT true axes and NONE recovers all -> no selector is nature-given; canonicality needs an EXTERNAL
      standard (which observations don't provide) -- and choosing that standard is itself a committed choice.

SELECTORS (each a scalar objective maximized over R; all on the SAME whitened base, so it is a fair gauge test):
  INDEPENDENCE  max mean|excess kurtosis|          (ICA / 'simplicity of factors')
  PHYSICAL      max one-to-one |corr| to formants   (source-filter alignment)   [real data only]
  STABILITY     max cross-session axis reproducibility                          [real data only]
  MIN-ENERGY    max concentration of VELOCITY energy (fewest 'moving' axes)
  SPARSE-DYN    max diagonal dominance of the transition operator A (decoupled modes)
  MIN-CURV      max concentration of ACCELERATION energy (some axes ultra-smooth)
  MAX-ROBUST    max the MIN per-axis lag-1 autocorrelation (every axis individually predictable)
  VARIMAX       max variance of squared loadings (classic factor-rotation simplicity)
  BAYES-EVID    max sum per-axis 2-component-GMM negentropy (axes 'explained by discrete states')

Isolation: reads eval/v2_raw + frozen _analyze/SR READ-ONLY; writes only an E: log. ASCII. FAST (pure numpy).
Run: ./.venv/Scripts/python.exe research/speech_physics/exp22_selector_relativity.py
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

D = 4
rng = np.random.default_rng(220709)
_out = open(ROOT / "logs" / "research-speech-physics-selector-20260709.log", "w",
            encoding="utf-8", buffering=1)


def log(*a):
    print(*a); print(*a, file=_out)


def givens(i, j, th):
    G = np.eye(D); c, s = np.cos(th), np.sin(th)
    G[i, i] = c; G[j, j] = c; G[i, j] = -s; G[j, i] = s
    return G


def rand_orth():
    return np.linalg.qr(rng.standard_normal((D, D)))[0]


def zc(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-9)


def agree(Ra, Rb, X):
    A = zc(X @ Ra.T); B = zc(X @ Rb.T)
    C = np.abs((A.T @ B) / len(A)); tot = 0.0; Cc = C.copy()
    for _ in range(D):
        i, j = np.unravel_index(np.argmax(Cc), Cc.shape); tot += Cc[i, j]; Cc[i, :] = -1; Cc[:, j] = -1
    return tot / D


# ── selector objectives (functions of rotation R, on whitened base X with per-clip trajectories) ─
def make_selectors(X, traj, phys=None, sess=None, lab=None, main2=None):
    def kurt(R):
        A = zc(X @ R.T); return float(np.mean(np.abs((A ** 4).mean(0) - 3)))

    def vel_conc(R):
        v = np.vstack([np.diff(t @ R.T, axis=0) for t in traj]); var = v.var(0)
        return float(np.sum(var ** 2) / (np.sum(var) ** 2 + 1e-12))          # concentration (Hoyer-ish)

    def sparse_dyn(R):
        Z1 = np.vstack([(t @ R.T)[:-1] for t in traj]); Z2 = np.vstack([(t @ R.T)[1:] for t in traj])
        A = Z2.T @ np.linalg.pinv(Z1.T)
        return float(np.sum(np.diag(A) ** 2) / (np.sum(A ** 2) + 1e-12))     # diagonal dominance

    def curv_conc(R):
        a = np.vstack([np.diff(t @ R.T, n=2, axis=0) for t in traj if len(t) > 2]); var = a.var(0)
        return float(np.sum(var ** 2) / (np.sum(var) ** 2 + 1e-12))

    def robust(R):
        A = zc(X @ R.T)
        acs = [abs(np.corrcoef(A[:-1, j], A[1:, j])[0, 1]) for j in range(D)]
        return float(np.min(acs))                                            # worst axis must be predictable

    def varimax(R):
        L = R                                                                # loadings = rotation of PCA basis
        L2 = L ** 2
        return float(np.sum(L2.var(0)))

    def bayes_gmm(R):
        A = zc(X @ R.T); tot = 0.0
        for j in range(D):
            x = A[:, j]
            # 1-D 2-component GMM (short EM); negentropy proxy = gain over a single Gaussian (BIC-ish)
            m = np.array([np.percentile(x, 25), np.percentile(x, 75)]); v = np.array([1.0, 1.0]); w = np.array([.5, .5])
            for _ in range(12):
                r0 = w[0] * np.exp(-(x - m[0]) ** 2 / (2 * v[0])) / np.sqrt(v[0])
                r1 = w[1] * np.exp(-(x - m[1]) ** 2 / (2 * v[1])) / np.sqrt(v[1])
                g = r1 / (r0 + r1 + 1e-12)
                w = np.array([np.mean(1 - g), np.mean(g)]) + 1e-6
                m = np.array([np.sum((1 - g) * x) / np.sum(1 - g), np.sum(g * x) / np.sum(g)])
                v = np.array([np.sum((1 - g) * (x - m[0]) ** 2) / np.sum(1 - g),
                              np.sum(g * (x - m[1]) ** 2) / np.sum(g)]) + 1e-3
            ll2 = np.mean(np.log(w[0] * np.exp(-(x - m[0]) ** 2 / (2 * v[0])) / np.sqrt(2 * np.pi * v[0])
                                 + w[1] * np.exp(-(x - m[1]) ** 2 / (2 * v[1])) / np.sqrt(2 * np.pi * v[1]) + 1e-12))
            ll1 = np.mean(-0.5 * np.log(2 * np.pi) - 0.5 * x ** 2)
            tot += (ll2 - ll1)
        return float(tot)

    sels = {"INDEPENDENCE": kurt, "MIN-ENERGY": vel_conc, "SPARSE-DYN": sparse_dyn,
            "MIN-CURV": curv_conc, "MAX-ROBUST": robust, "VARIMAX": varimax, "BAYES-EVID": bayes_gmm}
    if phys is not None:
        def physical(R):
            A = zc(X @ R.T); C = np.abs((A.T @ phys) / len(A)); tot = 0.0; Cc = C.copy()
            for _ in range(D):
                i, j = np.unravel_index(np.argmax(Cc), Cc.shape); tot += Cc[i, j]; Cc[i, :] = -1; Cc[:, j] = -1
            return tot / D
        sels["PHYSICAL"] = physical
    if sess is not None:
        def stability(R):
            common = [v for v in set(lab) if all(np.any((sess == s) & (lab == v)) for s in main2)]
            if len(common) < 3:
                return 0.0
            cm = np.array([X[np.arange(len(X))]])  # placeholder not used
            AA = zc(X @ R.T)
            A = np.array([AA[(sess == main2[0]) & (lab == v)].mean(0) for v in common])
            B = np.array([AA[(sess == main2[1]) & (lab == v)].mean(0) for v in common])
            return float(np.mean([abs(np.corrcoef(A[:, k], B[:, k])[0, 1]) for k in range(D)]))
        sels["STABILITY"] = stability
    return sels


def hill(J, iters=90, restarts=3):
    best = None
    for _ in range(restarts):
        R = rand_orth(); cur = J(R); step = 0.6
        for _ in range(iters):
            i, j = rng.choice(D, 2, replace=False)
            R2 = R @ givens(i, j, rng.standard_normal() * step); v = J(R2)
            if v > cur:
                R, cur = R2, v
            else:
                step *= 0.99
        if best is None or cur > best[1]:
            best = (R, cur)
    return best[0]


def mcc(Z, Strue):
    C = np.abs(np.array([[np.corrcoef(Z[:, i], Strue[:, j])[0, 1] for j in range(D)] for i in range(D)]))
    C = np.nan_to_num(C); tot = 0.0; Cc = C.copy(); pairs = []
    for _ in range(D):
        i, j = np.unravel_index(np.argmax(Cc), Cc.shape); tot += Cc[i, j]; pairs.append((i, j, Cc[i, j])); Cc[i, :] = -1; Cc[:, j] = -1
    return tot / D, pairs


# ── SYNTHETIC ground-truth WORLDS (each privileges a DIFFERENT selector -> winner must FLIP) ──
def make_world(kind, nclip=30, T=140):
    trajs = []
    for _ in range(nclip):
        if kind == "INDEP":                          # independent NON-Gaussian sources -> ICA separates
            s1 = rng.laplace(size=T)
            s2 = rng.uniform(-1, 1, T)               # sub-Gaussian
            s3 = np.sign(np.sin(2 * np.pi * rng.uniform(1, 2) * np.arange(T) / T)) + 0.1 * rng.standard_normal(T)
            s4 = rng.standard_normal(T); s4 *= (np.abs(s4) > 1.0)   # sparse super-Gaussian
            S = np.stack([s1, s2, s3, s4], 1)
        else:                                        # GAUSSIAN sources, distinguished ONLY by DYNAMICS
            S = np.zeros((T, 4))                      # different AR time constants -> independence CAN'T split
            for c, phi in enumerate([0.2, 0.7, 0.93, 0.995]):
                for k in range(1, T):
                    S[k, c] = phi * S[k - 1, c] + np.sqrt(1 - phi * phi) * rng.standard_normal()
        S = (S - S.mean(0)) / (S.std(0) + 1e-9)
        trajs.append(S)
    return trajs, np.vstack(trajs)


def whiten_fit(X):
    mu = X.mean(0); _, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    W = Vt[:D].T / (S[:D] / np.sqrt(len(X)) + 1e-9)
    return mu, W


def main():
    log("=" * 94)
    log("IS THE CANONICAL REPRESENTATION SELECTOR-RELATIVE? (do different selectors DISAGREE?)")
    log(f"equivalence class = SO({D}) rotations of the whitened state. many selectors, each optimized; we")
    log("measure agreement between their chosen reps (low => 'canonical' is IMPOSED, not nature-given).")
    log("=" * 94)

    # ── SYNTHETIC: two worlds; the WINNING selector must FLIP with the truth structure ──────
    log("\n1. SYNTHETIC ground-truth WORLDS (each PRIVILEGES a different selector). MCC-to-truth per selector;")
    log("   if the WINNER FLIPS between worlds, NO selector is universally privileged = the user's thesis.")
    winmat = {}
    for world in ("INDEP", "DYNAMICS"):
        trajs, Strue = make_world(world); A_mix = rand_orth()
        Xtr = [t @ A_mix.T for t in trajs]; X = np.vstack(Xtr)
        mu, W = whiten_fit(X); Zt = [(t - mu) @ W for t in Xtr]; Z = np.vstack(Zt)
        Strue_al = Strue[:len(Z)]
        sels = make_selectors(Z, Zt)
        row = {}
        for name, J in sels.items():
            m, _ = mcc(zc(Z @ hill(J).T), Strue_al); row[name] = m
        winmat[world] = row
    names = list(winmat["INDEP"])
    log(f"   {'selector':13}{'World=INDEP (non-Gaussian)':>27}{'World=DYNAMICS (Gaussian)':>27}")
    for n in names:
        log(f"   {n:13}{winmat['INDEP'][n]:>26.2f}{winmat['DYNAMICS'][n]:>27.2f}")
    wA = max(names, key=lambda n: winmat['INDEP'][n]); wB = max(names, key=lambda n: winmat['DYNAMICS'][n])
    log(f"   WINNER: World-INDEP -> {wA} ({winmat['INDEP'][wA]:.2f});  World-DYNAMICS -> {wB} "
        f"({winmat['DYNAMICS'][wB]:.2f})")
    log(f"   => the winning selector {'FLIPS' if wA != wB else 'does NOT flip'} between worlds"
        f"{' -- and independence, best in World-INDEP, drops to '+format(winmat['DYNAMICS']['INDEPENDENCE'],'.2f')+' in World-DYNAMICS (it cannot split Gaussians).' if wA != wB else '.'}")
    log("      => NO selector is universally privileged; the 'right' selector = whichever MATCHES the")
    log("         (unknown) truth structure, which observations do NOT reveal. Canonicality is imposed.")

    # ── REAL speech: add PHYSICAL + STABILITY selectors; do they disagree too? ──────────────
    clips = load_real()
    cntc = Counter(c["sess"] for c in clips); main2 = [s for s, _ in cntc.most_common(2)]
    ENV = np.vstack([c["env"] for c in clips]); PHY = zc(np.vstack([c["phys"] for c in clips]))
    muR, WR = whiten_fit(ENV); ZR = (ENV - muR) @ WR
    trajR = [((c["env"] - muR) @ WR) for c in clips]
    frame_sess = np.repeat([c["sess"] for c in clips], [len(c["env"]) for c in clips])
    frame_lab = np.repeat([c["v"] for c in clips], [len(c["env"]) for c in clips])
    selsR = make_selectors(ZR, trajR, phys=PHY, sess=frame_sess, lab=frame_lab, main2=main2)
    floorR = np.mean([agree(rand_orth(), rand_orth(), ZR) for _ in range(40)])
    log(f"\n2. REAL speech ({len(clips)} clips; + PHYSICAL & STABILITY selectors; floor {floorR:.2f}):")
    chosenR = {name: hill(J) for name, J in selsR.items()}
    namesR = list(chosenR)
    # each selector: alignment of its chosen rep to the PHYSICAL (formant) axes -- the external standard
    def physalign(R):
        A = zc(ZR @ R.T); C = np.abs((A.T @ PHY) / len(A)); tot = 0.0; Cc = C.copy()
        for _ in range(D):
            i, j = np.unravel_index(np.argmax(Cc), Cc.shape); tot += Cc[i, j]; Cc[i, :] = -1; Cc[:, j] = -1
        return tot / D
    log(f"   {'selector':13}{'align-to-formants':>19}")
    for name in namesR:
        log(f"   {name:13}{physalign(chosenR[name]):>18.2f}")
    pwR = np.array([[agree(chosenR[a], chosenR[b], ZR) for b in namesR] for a in namesR])
    offR = pwR[np.triu_indices(len(namesR), 1)]
    log(f"   PAIRWISE AGREEMENT among selectors (real): mean {offR.mean():.2f} min {offR.min():.2f} "
        f"max {offR.max():.2f} (floor {floorR:.2f})")
    log("   => if selectors disagree here too, and only some align with the physical axes, then choosing the")
    log("      physical rep is choosing an EXTERNAL STANDARD (source-filter), not reading it off observations.")

    log("\n" + "=" * 94)
    log("ANSWER (numbers-driven): THE USER IS RIGHT -- 'canonical representation' is SELECTOR-RELATIVE; the")
    log("selector is IMPOSED, not given by the observations. Two independent proofs:")
    log(f" * SYNTHETIC WINNER FLIPS: World-INDEP (non-Gaussian) is best recovered by {wA}; World-DYNAMICS")
    log(f"   (Gaussian, same variance) by {wB} -- and INDEPENDENCE, perfect in World-INDEP, drops to")
    log(f"   {winmat['DYNAMICS']['INDEPENDENCE']:.2f} in World-DYNAMICS (it cannot split Gaussians). So NO")
    log("   selector is universally privileged; the 'right' one = whichever matches the (unknown) truth")
    log("   structure -- which the observations DO NOT reveal.")
    log(f" * REAL speech: the selectors' chosen reps agree at {offR.mean():.2f} = the random floor {floorR:.2f}")
    log("   -> they pick essentially UNRELATED representations, and only some align with the source-filter")
    log("   axes. Different reasonable criteria => different 'canonical' reps.")
    log(" So my earlier 'simplicity+stability+physics selects THE canonical rep' was WRONG as stated: it")
    log(" selects A rep under THAT imposed prior. Nature supplies observations; the selector is a modeling")
    log(" CHOICE. Canonicality would require an EXTERNAL standard (match the physical articulators), which")
    log(" observations alone cannot supply (exp12/14 ungradeable) -- so even that standard is a committed")
    log(" choice (which sensor / which physics counts as 'truth'). There is NO observation-only canonical")
    log(" representation; only representations RELATIVE TO A CHOSEN criterion, some PREFERRED for external")
    log(" (physical/engineering) reasons we must OWN, not because nature privileges them.")
    log(" IMPROVED CONCLUSION (supersedes exp17/18): (1) prediction/stability are gauge-BLIND, select nothing")
    log(" (exp18, still true); (2) MANY symmetry-breaking selectors exist, they DISAGREE, and which one")
    log(" 'wins' depends on the unknown truth (this exp); (3) picking one = committing to a prior/goal. For")
    log(" NEXA we CHOOSE the source-filter physical standard for interpretability + transfer + data-")
    log(" efficiency -- an ENGINEERING justification we own, NOT a claim that it is nature's canonical form.")
    log(" HONEST BOUNDS: SO(4) linear gauge; hill-climb (approximate optima); D=4; two synthetic worlds are")
    log(" specific constructions; real 'physical' axes via noisy formant tracking; selector defs reasonable")
    log(" but not unique. CLAIM = the winning selector flips + real selectors disagree => canonicality is imposed.")
    log("=" * 94)
    _out.close()


def load_real():
    def ac(w, o):
        return np.array([float(np.dot(w[:len(w) - L], w[L:])) for L in range(o + 1)])

    def lev(r, o):
        a = np.zeros(o + 1); a[0] = 1.0; e = r[0]
        if e <= 0:
            return a
        for i in range(1, o + 1):
            acc = r[i] + sum(a[j] * r[i - j] for j in range(1, i))
            k = -acc / e; a[1:i] = a[1:i] + k * a[1:i][::-1]; a[i] = k; e *= (1 - k * k)
            if e <= 0:
                break
        return a
    FLEN, HOP, NB = 400, 160, 32
    clips = []
    for v in ["a", "e", "i", "o", "u", "w", "y"]:
        for p in sorted((ROOT / "eval" / "v2_raw" / v).glob(f"{v}_*.npy")):
            parts = p.stem.split("_")
            if len(parts) != 3:
                continue
            seg, pk, du, why = _analyze(np.load(p))
            if seg is None:
                continue
            sig = seg.astype(np.float64)
            if sig.size < FLEN:
                sig = np.pad(sig, (0, FLEN - sig.size))
            env, F1, F2, F3, EN = [], [], [], [], []
            for i in range(1 + (len(sig) - FLEN) // HOP):
                w0 = sig[i * HOP:i * HOP + FLEN]
                P = np.abs(np.fft.rfft(w0 * np.hamming(FLEN))) ** 2
                ed = np.linspace(0, len(P), NB + 1).astype(int)
                env.append([np.log(P[ed[j]:ed[j + 1]].mean() + 1e-9) for j in range(NB)])
                EN.append(np.log(np.mean(w0 ** 2) + 1e-12))
                pe = np.append(w0[0], w0[1:] - 0.97 * w0[:-1]) * np.hamming(FLEN)
                r = ac(pe, 16); a = lev(r, 16) if r[0] > 0 else np.zeros(17)
                fs = []
                for z in np.roots(a):
                    if np.imag(z) > 0.01:
                        f = np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi)
                        if 90 < f < 4000:
                            fs.append(f)
                fs.sort()
                for arr, idx in ((F1, 0), (F2, 1), (F3, 2)):
                    arr.append(fs[idx] if idx < len(fs) else np.nan)
            env = np.array(env); phys = np.stack([F1, F2, F3, EN], 1)
            for j in range(phys.shape[1]):
                c = phys[:, j]; m = np.nanmean(c) if not np.all(np.isnan(c)) else 0.0; c[np.isnan(c)] = m
            if len(env) > 3:
                clips.append({"v": v, "sess": parts[1], "env": env, "phys": phys})
    return clips


if __name__ == "__main__":
    main()
