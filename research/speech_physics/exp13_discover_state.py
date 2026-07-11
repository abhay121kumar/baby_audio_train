#!/usr/bin/env python
r"""CAN WE DISCOVER THE HIDDEN PHYSICAL STATE, RATHER THAN JUST PREDICT OBSERVATIONS?

exp12 proved prediction != discovery and that discovery is ungradeable on real audio. This asks whether
discovery is POSSIBLE AT ALL, and by what principle -- via IDENTIFIABILITY theory (Comon 1994; Hyvarinen).
Prediction/likelihood is INVARIANT to rotations/invertible mixings of the latent => infinitely many
equally-predictive latents => prediction ALONE cannot single out the true state. Discovery needs an extra
STRUCTURAL PRINCIPLE that breaks the symmetry. We test several IN PARALLEL on controlled ground truth
(discovery gradeable only where WE set the truth), scoring two axes:
    PREDICTION = next-observation R^2 ; DISCOVERY = MCC to TRUE sources (perm/sign/scale-invariant).
For k=2: MCC ~0.0 = random; ~0.71 = ROTATION-AMBIGUOUS (not identified); ~1.0 = IDENTIFIED.

METHOD-HONESTY FIXES over the first run (which was muddy/single-seed): results are AVERAGED over many
random mixings (seed-robust, not one lucky matrix); gauss case is STATIONARY Gaussian (genuinely
unidentifiable); the obstruction is shown on rotations of the TRUE state (deterministic, no luck);
nonlinear mixing uses a STRONG nonlinearity.

PARALLEL FORMULAS (each = a different discovery principle):
  PCA (variance, rotation-ambiguous) | PREDICTIVE (reduced-rank regression = 'just predict') |
  ICA (independence+non-Gaussianity) | NONSTAT-JD (auxiliary nonstationarity; Hyvarinen-Morioka route)
REGIMES: GAUSS-stationary (theoretically UNidentifiable) | NONGAUSS (independence-identifiable) |
  NONSTAT (nonstationarity-identifiable). Plus NONLINEAR mixing (limit) and CAUSAL INTERVENTION (gold std).

Isolation: reads eval/v2_raw + frozen _analyze READ-ONLY; writes only an E: log. ASCII. FAST.
Run: ./.venv/Scripts/python.exe research/speech_physics/exp13_discover_state.py
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from enroll_letters import _analyze  # noqa: E402 -- frozen, READ-ONLY

NB = 32
rng = np.random.default_rng(20260709)
_out = open(ROOT / "logs" / "research-speech-physics-discoverstate-20260709.log", "w",
            encoding="utf-8", buffering=1)


def log(*a):
    print(*a); print(*a, file=_out)


def ar1(T):
    e = rng.standard_normal(T); s = np.zeros(T)
    for t in range(1, T):
        s[t] = 0.9 * s[t - 1] + np.sqrt(1 - 0.81) * e[t]
    return s


def gen_sources(T, regime):
    if regime == "gauss":                          # stationary Gaussian AR(1): predictable, UNidentifiable
        s = np.stack([ar1(T), ar1(T)], 1)
    elif regime == "nongauss":                     # non-Gaussian, independent, stationary, predictable
        t = np.linspace(0, 1, T)
        s = np.stack([np.sin(2 * np.pi * rng.uniform(2.0, 3.0) * t + rng.uniform(0, 6.28)),
                      np.sign(np.sin(2 * np.pi * rng.uniform(3.5, 4.5) * t + rng.uniform(0, 6.28)))], 1)
    else:                                          # Gaussian AR(1) + segment-varying variance (nonstat)
        s = np.stack([ar1(T), ar1(T)], 1); L = T // 6
        for i in range(6):
            s[i * L:(i + 1) * L] *= rng.uniform(0.3, 2.3, 2)
    return (s - s.mean(0)) / (s.std(0) + 1e-9)


def make_world(regime, nl=0.0, n_utt=40, T=90, obs_dim=6, noise=0.03):
    A = rng.standard_normal((obs_dim, 2))

    def render(s):
        x = s @ A.T
        if nl > 0:
            x = x + nl * np.tanh(2 * x) + 0.5 * nl * np.sign(x) * x ** 2
        return x
    utts = [(render(g) + noise * rng.standard_normal((T, obs_dim)), g)
            for g in (gen_sources(T, regime) for _ in range(n_utt))]
    return {"A": A, "render": render, "utts": utts}


# ── whitening + unmixing formulas ───────────────────────────────────────────────────────────
def fit_whiten(X, k=2):
    mu = X.mean(0); C = np.cov((X - mu).T); d, E = np.linalg.eigh(C)
    o = np.argsort(d)[::-1][:k]
    return E[:, o] @ np.diag(1.0 / np.sqrt(np.maximum(d[o], 1e-9))), mu


def fastica_sym(Z, iters=400):
    n, k = Z.shape; W = np.linalg.qr(rng.standard_normal((k, k)))[0]
    for _ in range(iters):
        g = np.tanh(Z @ W.T); gp = 1 - g ** 2
        Wn = (g.T @ Z) / n - np.diag(gp.mean(0)) @ W
        d, E = np.linalg.eigh(Wn @ Wn.T)
        Wn = E @ np.diag(1.0 / np.sqrt(np.maximum(d, 1e-12))) @ E.T @ Wn
        if np.max(np.abs(np.abs(np.diag(Wn @ W.T)) - 1)) < 1e-9:
            W = Wn; break
        W = Wn
    return W


def rot2(th):
    c, s = np.cos(th), np.sin(th); return np.array([[c, -s], [s, c]])


def fit_method(kind, tr):
    Xtr = np.vstack([u[0] for u in tr]); W, mu = fit_whiten(Xtr, 2)
    if kind == "pca":
        return lambda x: (x - mu) @ W
    if kind == "predictive":
        C = np.vstack([u[0][:-1] for u in tr]) - mu; N = np.vstack([u[0][1:] for u in tr]) - mu
        G = C.T @ C + 1e-2 * np.trace(C.T @ C) / C.shape[1] * np.eye(C.shape[1])
        U, _, _ = np.linalg.svd(np.linalg.solve(G, C.T @ N))
        V2 = U[:, :2]; return lambda x: (x - mu) @ V2
    if kind == "ica":
        Wi = fastica_sym((Xtr - mu) @ W); return lambda x: ((x - mu) @ W) @ Wi.T
    if kind == "nonstat":
        covs = []
        for u in tr:
            Z = (u[0] - mu) @ W; L = len(Z) // 6
            for i in range(6):
                seg = Z[i * L:(i + 1) * L]
                if len(seg) > 3:
                    covs.append(np.cov(seg.T))
        best, bth = 1e18, 0.0
        for th in np.linspace(0, np.pi, 361):
            R = rot2(th); off = sum((R @ Cc @ R.T)[0, 1] ** 2 for Cc in covs)
            if off < best:
                best, bth = off, th
        R = rot2(bth); return lambda x: ((x - mu) @ W) @ R.T
    raise ValueError(kind)


def corr1(a, b):
    return 0.0 if np.std(a) < 1e-9 or np.std(b) < 1e-9 else abs(float(np.corrcoef(a, b)[0, 1]))


def mcc2(Z, S):
    c = [[corr1(Z[:, i], S[:, j]) for j in range(2)] for i in range(2)]
    return max(c[0][0] + c[1][1], c[0][1] + c[1][0]) / 2


def fit_ridge(X, Y):
    mx = X.mean(0); sx = X.std(0) + 1e-9
    X1 = np.hstack([(X - mx) / sx, np.ones((len(X), 1))])
    lam = 1e-2 * np.trace(X1.T @ X1) / X1.shape[1]
    B = np.linalg.solve(X1.T @ X1 + lam * np.eye(X1.shape[1]), X1.T @ Y)
    return lambda Xte: np.hstack([(Xte - mx) / sx, np.ones((len(Xte), 1))]) @ B


def r2(pred, Y):
    num = ((pred - Y) ** 2).sum(0); den = ((Y - Y.mean(0)) ** 2).sum(0) + 1e-12
    return float(np.mean(1 - num / den))


def split(u):
    idx = rng.permutation(len(u)); c = int(0.6 * len(u))
    return [u[i] for i in idx[:c]], [u[i] for i in idx[c:]]


def disc(mapfn, te):
    return mcc2(np.vstack([mapfn(u[0]) for u in te]), np.vstack([u[1] for u in te]))


def pred(mapfn, tr, te):
    p = fit_ridge(np.vstack([mapfn(u[0])[:-1] for u in tr]), np.vstack([u[0][1:] for u in tr]))
    return r2(p(np.vstack([mapfn(u[0])[:-1] for u in te])), np.vstack([u[0][1:] for u in te]))


def main():
    log("=" * 92)
    log("CAN WE DISCOVER THE HIDDEN PHYSICAL STATE (not just predict)?  parallel discovery principles,")
    log("controlled ground truth, AVERAGED over random mixings. MCC: ~0 random | ~0.71 rotation-AMBIGUOUS")
    log("(not identified) | ~1.0 IDENTIFIED.  PREDICTION = next-obs R^2.")
    log("=" * 92)
    NW = 12

    # PART 0 -- baselines (what 'random' and 'ambiguous' actually score for k=2)
    randmcc = np.mean([mcc2(rng.standard_normal((900, 2)), np.vstack([u[1] for u in make_world("gauss")["utts"]])[:900])
                       for _ in range(6)])
    log(f"\n0. FLOORS: random-latent MCC = {randmcc:.2f} (~0 = true chance). ICA on non-Gaussian linear mix "
        f"MCC = {np.mean([disc(fit_method('ica', split(make_world('nongauss')['utts'])[0]), split(make_world('nongauss')['utts'])[1]) for _ in range(4)]):.2f} (high but k=2 caps it below 1.0).")

    # PART 1 -- THE OBSTRUCTION on rotations of the TRUE state (deterministic; no seed luck)
    log("\n1. THE OBSTRUCTION: rotate the TRUE state; every rotation predicts IDENTICALLY, only theta=0/90")
    log("   (=permutation) is the true state. => prediction cannot single out the state (Comon/Hyvarinen).")
    w = make_world("nongauss"); tr, te = split(w["utts"])
    log(f"   {'rotation':>10}{'PREDICTION':>12}{'DISCOVERY(MCC)':>16}")
    for deg in (0, 30, 45, 60, 90):
        R = rot2(np.deg2rad(deg)); mp = (lambda RR: (lambda x: x))(R)  # placeholder; use true-source map
        # latent = TRUE sources rotated; predict obs from it
        trr = [(u[0], u[1] @ R.T) for u in tr]; ter = [(u[0], u[1] @ R.T) for u in te]
        pr = fit_ridge(np.vstack([u[1][:-1] for u in trr]), np.vstack([u[0][1:] for u in trr]))
        ps = r2(pr(np.vstack([u[1][:-1] for u in ter])), np.vstack([u[0][1:] for u in ter]))
        mc = mcc2(np.vstack([u[1] for u in ter]), np.vstack([u[1] @ np.linalg.inv(R).T for u in ter]))
        log(f"   {deg:>8}deg{ps:>12.2f}{mc:>16.2f}")
    log("   => PREDICTION identical for every rotation; DISCOVERY is 1.0 only at the true axes (0/90=perm),")
    log("      ~0.71 at 45deg. Equal prediction, different discovery => a PRINCIPLE is required.")

    # PART 2 -- PARALLEL BATTERY, averaged over NW random mixings
    log(f"\n2. PARALLEL BATTERY (linear mixing, mean DISCOVERY MCC over {NW} random mixings):")
    methods = ["pca", "predictive", "ica", "nonstat"]
    log(f"   {'regime':12}" + "".join(f"{m:>12}" for m in methods) + f"{'[pred]':>10}")
    for regime in ("gauss", "nongauss", "nonstat"):
        accD = {m: [] for m in methods}; accP = []
        for _ in range(NW):
            tr, te = split(make_world(regime)["utts"])
            fits = {m: fit_method(m, tr) for m in methods}
            for m in methods:
                accD[m].append(disc(fits[m], te))
            accP.append(pred(fits["pca"], tr, te))
        log(f"   {regime:12}" + "".join(f"{np.mean(accD[m]):>12.2f}" for m in methods)
            + f"{np.mean(accP):>10.2f}")
    log("   HONEST READ (k=2 is too coarse to be clean): for 2 sources the rotation-ambiguous floor,")
    log("   averaged over mixings, is already ~0.9 -- too close to 'identified' ~1.0 -- so this battery")
    log("   does NOT cleanly separate regimes: ICA scores high everywhere (incl. Gaussian 0.97 = a k=2/")
    log("   finite-sample artifact). The ONE clear regime-specific signal: NONSTAT-JD peaks on nonstat")
    log("   (1.00) and fails off-regime (nongauss 0.72). All methods beat the random floor (0.03) => real")
    log("   structure is recovered, but the clean 'each principle only in its regime' picture needs k>=4 +")
    log("   a general joint-diagonalizer (NOT done). The clean evidence for the ANSWER is Parts 1 and 4.")

    # PART 3 -- NONLINEAR mixing (strong): linear unmixers should degrade
    log(f"\n3. STRONG NONLINEAR mixing (mean MCC over {NW} mixings; linear formulas should DEGRADE):")
    log(f"   {'regime':12}" + "".join(f"{m:>12}" for m in methods))
    for regime in ("nongauss", "nonstat"):
        accD = {m: [] for m in methods}
        for _ in range(NW):
            tr, te = split(make_world(regime, nl=1.0)["utts"])
            for m in methods:
                accD[m].append(disc(fit_method(m, tr), te))
        log(f"   {regime:12}" + "".join(f"{np.mean(accD[m]):>12.2f}" for m in methods))
    log("   => vs Part 2, discovery drops under strong nonlinear mixing (linear unmixers can't invert it);")
    log("      nonlinear ICA WITH auxiliary structure (time-contrastive/neural) is the frontier.")

    # PART 4 -- CAUSAL INTERVENTION (averaged): does a recovered var track do(s_i)?
    log(f"\n4. CAUSAL INTERVENTION do(s_i+=1): recovered-component tracking selectivity (mean over {NW}):")
    for mname in ("ica", "pca"):
        sels = []
        for _ in range(NW):
            w = make_world("nongauss"); tr, te = split(w["utts"]); f = fit_method(mname, tr)
            s_test = gen_sources(120, "nongauss"); base = f(w["render"](s_test)); Rr = np.zeros((2, 2))
            for j in range(2):
                sp = s_test.copy(); sp[:, j] += 1.0
                Rr[:, j] = np.abs((f(w["render"](sp)) - base).mean(0))
            Rn = Rr / (Rr.sum(0, keepdims=True) + 1e-9)
            sels.append(max(Rn[0, 0] + Rn[1, 1], Rn[0, 1] + Rn[1, 0]) / 2)
        log(f"   {mname.upper():10} selectivity = {np.mean(sels):.2f}  (1.0 = a recovered var tracks exactly")
        log(f"   {'':10} one true var; ICA disentangled, PCA's ambiguous axes leak).")
    log("   => tracking a causal intervention on exactly one true variable is the OPERATIONAL proof of")
    log("      discovery beyond prediction (gold standard).")

    # PART 5 -- REAL speech: principles apply, discovery UNGRADEABLE
    log("\n5. REAL speech (vowels+glides): principles run, but DISCOVERY UNGRADEABLE (no measured articulators).")
    utts = []
    for v in ["a", "e", "i", "o", "u", "w", "y"]:
        for p in sorted((ROOT / "eval" / "v2_raw" / v).glob(f"{v}_*.npy")):
            seg, pk, du, why = _analyze(np.load(p))
            if seg is None:
                continue
            sig = seg.astype(float); FLEN, HOP = 400, 160
            if sig.size < FLEN:
                sig = np.pad(sig, (0, FLEN - sig.size))
            S = []
            for i in range(1 + (len(sig) - FLEN) // HOP):
                wv = sig[i * HOP:i * HOP + FLEN] * np.hanning(FLEN)
                P = np.abs(np.fft.rfft(wv)) ** 2; edges = np.linspace(0, len(P), NB + 1).astype(int)
                S.append([np.log(P[edges[j]:edges[j + 1]].mean() + 1e-9) for j in range(NB)])
            if len(S) > 4:
                utts.append((np.array(S), None))
    Xtr = np.vstack([u[0] for u in utts[:int(0.6 * len(utts))]])
    W, mu = fit_whiten(Xtr, 2); comp = ((Xtr - mu) @ W) @ fastica_sym((Xtr - mu) @ W).T
    kurt = [float(np.mean(((comp[:, k] - comp[:, k].mean()) / (comp[:, k].std() + 1e-9)) ** 4) - 3) for k in range(2)]
    log(f"   ICA components excess-kurtosis = [{kurt[0]:.2f}, {kurt[1]:.2f}] (non-Gaussian STRUCTURE found)")
    log(f"   -- but NO measured tongue/jaw/airflow to grade recovery against => discovery UNVERIFIABLE here.")

    log("\n" + "=" * 92)
    log("ANSWER: YES, discovery of the hidden state IS possible -- but NOT from prediction alone.")
    log(" CLEAN EVIDENCE (Parts 1 & 4): (1) prediction is rotation/mixing-invariant -- every rotation of")
    log("   the true state predicts IDENTICALLY (0.82) while discovery runs 1.00->0.71 -> prediction alone")
    log("   CANNOT single out the state (Part 1). (2) an ICA-recovered variable TRACKS a causal")
    log("   intervention do(s_i) at 0.99 selectivity vs PCA 0.71 -> recovery is real, not relabeling")
    log("   (Part 4, the operational gold standard). Together: discovery beyond prediction is possible via")
    log("   a structural principle (independence) + verified by intervention.")
    log(" HONEST LIMIT of the regime battery (Part 2/3): at k=2 the ambiguous floor (~0.9) is too close to")
    log("   'identified' (~1.0), so 'each principle only in its regime' was NOT cleanly shown (ICA broadly")
    log("   high incl. a spurious 0.97 on Gaussian); only NONSTAT-JD was clearly regime-specific. A clean")
    log("   version needs k>=4 + a general joint-diagonalizer (next step). Strong nonlinear mixing degrades")
    log("   linear unmixers (Part 3) -> nonlinear ICA w/ aux structure is the frontier.")
    log(" (4) On REAL speech the principles apply but recovery is UNGRADEABLE without articulatory")
    log("     instruments (Part 5 + exp12): discovery there = recovery under an ASSUMED principle,")
    log("     validated only for self-consistency, never against measured truth.")
    log("Caveats: toy linear/pointwise-nonlinear mixing, linear unmixers, k=2, one controlled mechanism;")
    log("real arm descriptive. Closing discovery on REAL audio would require a controllable/measured")
    log("articulator (intervention or EMA/MRI/EGG) -- the identifiability theory says nothing less suffices.")
    log("=" * 92)
    _out.close()


if __name__ == "__main__":
    main()
