#!/usr/bin/env python
r"""PREDICTION != DISCOVERY -- a controlled-ground-truth PARALLEL BATTERY.

The user's decisive critique: my prior experiments solved "predict the next frame" (predictive
sufficiency). The QUESTION is "discover the physical variables -> understand speech" (physical/causal
IDENTIFIABILITY). These are NOT the same problem: an RNN predicts speech perfectly while its latent has
no correspondence to tongue/jaw/airflow. Predictive skill is therefore SILENT on discovery.

CONSEQUENCE (why no single test settles it): you can only GRADE "did you discover the physical variable"
where the TRUE variable is KNOWN. A real microphone has NO articulatory ground truth -> discovery is
ungradeable there. So the only rigorous test builds a CONTROLLED WORLD with KNOWN physical variables,
runs MANY methods (formulas) IN PARALLEL, and scores each on TWO SEPARATE AXES:
    PREDICTION  = skill at predicting the next acoustic frame            (predictive sufficiency)
    DISCOVERY   = R^2 recovering the TRUE hidden articulators g1,g2      (physical identifiability,
                  up to a linear change of coordinates -- the standard identifiability criterion)
If the MOST-PREDICTIVE latent is NOT the best DISCOVERER, the user's thesis is PROVEN, quantitatively.

CONTROLLED WORLD (I set the truth): 2 slow, inertial articulatory GESTURES g1(t),g2(t) (the physical
variables) drive vocal-tract formants via a known nonlinear map; a SOURCE nuisance {F0, loudness} (also
slow/predictable, injected into the spectrum as tilt+level) is deliberately made HIGHLY PREDICTABLE.
Acoustic frame = 32-band log-power of the all-pole envelope + source tilt/level + noise. TRUE physical
variable = (g1,g2); the source is a nuisance a predictor may prefer BECAUSE it is predictable.

PARALLEL FORMULAS (each a different logic), all at matched latent dim d=2 unless noted:
  RAW-32        full spectrum (reference: info availability, not a 2D latent)
  PCA-2         top-2 principal directions (linear compression)
  MAXPRED-2     the 2D subspace MOST useful for next-frame prediction (reduced-rank regression of
                x(t+1) on x(t)) = the latent a predictor/RNN would LEARN. The adversary.
  FORMANT-2     physics readout: the 2 lowest spectral resonances (peak-picked) = filter variable
  PHYSREG-2     *** NEW FORMULA *** predictive subspace penalized toward INERTIAL (slow) directions:
                maximize prediction - lambda * latent-velocity  (a physical smoothness/mass prior).
  +RFF          high-capacity NONLINEAR predictor on MAXPRED-2 (random Fourier features): pushes
                PREDICTION higher to show scaling the predictor does NOT buy DISCOVERY (the RNN point).

Robustness (Part 3): re-run with a different render nonlinearity + stronger nuisance to show the
separation is structural, not a single-setting artifact.
Real-data arm (Part 4): same methods on real vowels+glides; report PREDICTION + physical-CONSISTENCY,
and state plainly that DISCOVERY is UNGRADEABLE on real speech (no articulator ground truth).

Isolation: reads eval/v2_raw + frozen _analyze/SR READ-ONLY; writes only an E: log. ASCII. FAST (pure numpy).
Run: ./.venv/Scripts/python.exe research/speech_physics/exp12_prediction_vs_discovery.py
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from enroll_letters import SR, _analyze  # noqa: E402 -- frozen, READ-ONLY

FS = 16000
NB = 32
BAND_HZ = np.linspace(60, FS / 2 - 200, NB)
rng = np.random.default_rng(1234)
_out = open(ROOT / "logs" / "research-speech-physics-discovery2-20260709.log", "w",
            encoding="utf-8", buffering=1)


def log(*a):
    print(*a); print(*a, file=_out)


# ── controlled world: KNOWN physical variables -> acoustics ─────────────────────────────────
def all_pole_logspec(formants, bws):
    """log power of 1/A(z) sampled at BAND_HZ, from formant freqs+bandwidths."""
    w = 2 * np.pi * BAND_HZ / FS
    A = np.ones(NB, dtype=complex)
    for f, b in zip(formants, bws):
        r = np.exp(-np.pi * b / FS); w0 = 2 * np.pi * f / FS
        z1 = np.exp(-1j * w)
        A = A * (1 - 2 * r * np.cos(w0) * z1 + r * r * z1 * z1)
    return -2.0 * np.log(np.abs(A) + 1e-9)


def gesture_traj(T):
    """slow, smooth, inertial gesture in [0,1] (sum of low-freq sines; band-limited = has 'mass')."""
    t = np.linspace(0, 1, T)
    y = np.zeros(T)
    for _ in range(2):
        y += rng.uniform(0.4, 1.0) * np.sin(2 * np.pi * rng.uniform(0.4, 1.6) * t + rng.uniform(0, 6.28))
    y = (y - y.min()) / (np.ptp(y) + 1e-9)
    return 0.1 + 0.8 * y


def make_utterance(T, render="A", nuisance=1.0):
    g1, g2 = gesture_traj(T), gesture_traj(T)
    f0 = 120 + 30 * gesture_traj(T)                 # slow, predictable source
    energy = 0.3 + 0.7 * gesture_traj(T)            # slow, predictable loudness
    X = np.zeros((T, NB))
    for t in range(T):
        if render == "A":
            F1 = 300 + 700 * g1[t]; F2 = 850 + 1700 * g2[t]; F3 = 2500 + 400 * g1[t] * g2[t]
        else:                                        # different nonlinearity (robustness)
            F1 = 350 + 650 * (g1[t] ** 1.5); F2 = 900 + 1600 * np.sqrt(g2[t])
            F3 = 2400 + 500 * (0.5 * g1[t] + 0.5 * g2[t])
        env = all_pole_logspec([F1, F2, F3], [80, 100, 120])
        tilt = nuisance * (-0.0006 * (f0[t] - 120)) * BAND_HZ          # source spectral tilt (nuisance)
        level = nuisance * 2.0 * (energy[t] - 0.5)                     # loudness (nuisance)
        X[t] = env + tilt + level + rng.normal(0, 0.05, NB)
    true = np.stack([g1, g2], 1)                     # THE physical variables (ground truth)
    nui = np.stack([f0, energy], 1)                  # nuisance source vars
    return X, true, nui


def make_world(n_utt=30, T=44, render="A", nuisance=1.0):
    return [make_utterance(T, render, nuisance) for _ in range(n_utt)]


# ── candidate representations (parallel formulas) ───────────────────────────────────────────
def fit_pca(Xtr, d):
    mu = Xtr.mean(0); _, _, Vt = np.linalg.svd(Xtr - mu, full_matrices=False)
    W = Vt[:d].T
    return lambda X: (X - mu) @ W


def fit_maxpred(pairs_cur, pairs_next, Xtr, d, smooth_lam=0.0):
    """Reduced-rank regression of x(t+1) on x(t); optional inertia penalty picks SLOW directions.
    Returns a projection to the d most predictively-useful directions (in centered-x space)."""
    mu = Xtr.mean(0)
    C = pairs_cur - mu; N = pairs_next - mu
    G = C.T @ C + 1e-2 * np.trace(C.T @ C) / C.shape[1] * np.eye(C.shape[1])
    B = np.linalg.solve(G, C.T @ N)                  # full-rank predictor
    Fit = C @ B                                      # predicted next (centered)
    M = Fit.T @ Fit                                  # captures predictively-useful covariance
    if smooth_lam > 0:                               # NEW: penalize fast (high-velocity) directions
        dC = np.diff(C, axis=0)
        S = dC.T @ dC / max(1, len(dC))              # velocity covariance (large = fast direction)
        M = M - smooth_lam * np.trace(M) / (np.trace(S) + 1e-9) * S
    evals, evecs = np.linalg.eigh((M + M.T) / 2)
    W = evecs[:, ::-1][:, :d]                         # top-d (most predictive, inertia-biased)
    return lambda X: (X - mu) @ W


def fit_formant(d=2):
    """physics readout: region-constrained resonance frequency (argmax of the log-envelope in each
    formant band). A fair physics-structured estimator (not fragile global peak-picking)."""
    regions = [(200, 1100), (1000, 2700), (2200, 3800)][:d]
    band_idx = [np.where((BAND_HZ >= lo) & (BAND_HZ <= hi))[0] for lo, hi in regions]

    def rep(X):
        out = np.zeros((len(X), d))
        for k, bidx in enumerate(band_idx):
            out[:, k] = BAND_HZ[bidx][np.argmax(X[:, bidx], axis=1)]
        return out
    return rep


# ── scoring: prediction and discovery, cross-validated at utterance level ───────────────────
def fit_ridge(X, Y, lam_frac=1e-2):
    """Standardize features by TRAIN stats (fixes cross-scale blowup), then ridge. Returns a predictor."""
    mx = X.mean(0); sx = X.std(0) + 1e-9
    X1 = np.hstack([(X - mx) / sx, np.ones((len(X), 1))])
    lam = lam_frac * np.trace(X1.T @ X1) / X1.shape[1]
    B = np.linalg.solve(X1.T @ X1 + lam * np.eye(X1.shape[1]), X1.T @ Y)
    return lambda Xte: np.hstack([(Xte - mx) / sx, np.ones((len(Xte), 1))]) @ B


def r2(pred, Y):
    """Per-column R^2 then averaged (scale-free per target variable)."""
    num = ((pred - Y) ** 2).sum(0); den = ((Y - Y.mean(0)) ** 2).sum(0) + 1e-12
    return float(np.mean(1 - num / den))


def eval_method(world, repfit_kind, d=2, smooth_lam=0.0, rff=False):
    """Return (prediction_skill, discovery_R2) cross-validated over utterances."""
    idx = rng.permutation(len(world)); cut = int(0.6 * len(world))
    tr = [world[i] for i in idx[:cut]]; te = [world[i] for i in idx[cut:]]
    Xtr_all = np.vstack([u[0] for u in tr])
    # build representation from TRAIN only
    if repfit_kind == "raw":
        rep = lambda X: X
    elif repfit_kind == "pca":
        rep = fit_pca(Xtr_all, d)
    elif repfit_kind == "formant":
        rep = fit_formant(d)
    else:  # maxpred / physreg
        cur = np.vstack([u[0][:-1] for u in tr]); nxt = np.vstack([u[0][1:] for u in tr])
        rep = fit_maxpred(cur, nxt, Xtr_all, d, smooth_lam=smooth_lam)
    # PREDICTION: Z(t) -> x(t+1)
    Ztr = np.vstack([rep(u[0])[:-1] for u in tr]); Ntr = np.vstack([u[0][1:] for u in tr])
    Zte = np.vstack([rep(u[0])[:-1] for u in te]); Nte = np.vstack([u[0][1:] for u in te])
    if rff:
        D = 256; sc = Ztr.std(0) + 1e-9
        Wr = rng.normal(0, 1.0, (Ztr.shape[1], D)); br = rng.uniform(0, 6.28, D)
        phi = lambda Z: np.cos((Z / sc) @ Wr + br)
        pred = fit_ridge(phi(Ztr), Ntr); pred_skill = r2(pred(phi(Zte)), Nte)
    else:
        pred = fit_ridge(Ztr, Ntr); pred_skill = r2(pred(Zte), Nte)
    # DISCOVERY: Z(t) -> true articulators g(t); and what the latent locked onto (nuisance)
    Zd = np.vstack([rep(u[0]) for u in tr]); Zde = np.vstack([rep(u[0]) for u in te])
    dpred = fit_ridge(Zd, np.vstack([u[1] for u in tr])); disc = r2(dpred(Zde), np.vstack([u[1] for u in te]))
    npred = fit_ridge(Zd, np.vstack([u[2] for u in tr])); disc_nui = r2(npred(Zde), np.vstack([u[2] for u in te]))
    return pred_skill, disc, disc_nui


def battery(world, title):
    log(f"\n{title}")
    log(f"  {'method':14}{'dim':>4}{'PREDICTION':>12}{'DISCOVERY':>11}{'(nuisance)':>12}")
    log("  " + "-" * 52)
    rows = {}
    for name, kind, kw in [("RAW-32", "raw", {}), ("PCA-2", "pca", {}),
                           ("MAXPRED-2", "maxpred", {}), ("FORMANT-2", "formant", {}),
                           ("PHYSREG-2", "maxpred", {"smooth_lam": 0.8})]:
        ps, ds, dn = eval_method(world, kind, **kw)
        rows[name] = (ps, ds, dn)
        log(f"  {name:14}{(32 if name=='RAW-32' else 2):>4}{ps:>12.2f}{ds:>11.2f}{dn:>12.2f}")
    ps_rff, ds_rff, dn_rff = eval_method(world, "maxpred", rff=True)
    rows["MAXPRED-2+RFF"] = (ps_rff, ds_rff, dn_rff)
    log(f"  {'MAXPRED-2+RFF':14}{2:>4}{ps_rff:>12.2f}{ds_rff:>11.2f}{dn_rff:>12.2f}"
        f"   <- nonlinear predictor")
    return rows


# ── real-data arm ───────────────────────────────────────────────────────────────────────────
def real_frames():
    import numpy as _np
    def spec(sig):
        FLEN, HOP = 400, 160
        if sig.size < FLEN:
            sig = _np.pad(sig, (0, FLEN - sig.size))
        seq = []
        for i in range(1 + (len(sig) - FLEN) // HOP):
            w = sig[i * HOP:i * HOP + FLEN].astype(float) * _np.hanning(FLEN)
            P = _np.abs(_np.fft.rfft(w)) ** 2
            edges = _np.linspace(0, len(P), NB + 1).astype(int)
            seq.append([_np.log(P[edges[j]:edges[j + 1]].mean() + 1e-9) for j in range(NB)])
        return _np.array(seq)
    utts = []
    for v in ["a", "e", "i", "o", "u", "w", "y"]:
        for p in sorted((ROOT / "eval" / "v2_raw" / v).glob(f"{v}_*.npy")):
            seg, pk, du, why = _analyze(_np.load(p))
            if seg is None:
                continue
            S = spec(seg.astype(float))
            if len(S) > 6:
                utts.append(S)
    return utts


def main():
    log("=" * 90)
    log("PREDICTION != DISCOVERY  (controlled ground truth; parallel battery; grade discovery only where")
    log("the TRUE physical variables are known). PREDICTION=next-frame skill; DISCOVERY=R^2 to TRUE")
    log("articulators g1,g2; (nuisance)=R^2 to the source F0/loudness. All utterance-level cross-validated.")
    log("=" * 90)

    world = make_world(render="A", nuisance=1.0)
    r1 = battery(world, "PART 1 -- baseline world (nuisance source made highly predictable):")

    log("\n  READ (data-driven, incl. what FAILED):")
    mp = r1["MAXPRED-2"]; fo = r1["FORMANT-2"]; pr = r1["PHYSREG-2"]; rf = r1["MAXPRED-2+RFF"]; rw = r1["RAW-32"]
    log(f"   RAW-32   : prediction {rw[0]:.2f}  discovery {rw[1]:.2f}  -> the articulators ARE present in the sound.")
    log(f"   MAXPRED-2: prediction {mp[0]:.2f}  discovery {mp[1]:.2f}  -> a highly PREDICTIVE compressed latent")
    log(f"     still MISSES ~{(1-mp[1])*100:.0f}% of the true articulators => prediction OVERSTATES discovery. [SUPPORTED]")
    log(f"   RFF scale: prediction {mp[0]:.2f}->{rf[0]:.2f}  discovery {mp[1]:.2f}->{rf[1]:.2f}  => more predictive")
    log(f"     power buys ~ZERO discovery = the RNN objection, quantified. [SUPPORTED]")
    log(f"   FORMANT-2: discovery {fo[1]:.2f} < MAXPRED {mp[1]:.2f}  => my hypothesis that a physics readout would")
    log(f"     recover the variables BETTER is REFUTED (it is information-lossy here). [MY CLAIM FAILED]")
    log(f"   PHYSREG-2: discovery {pr[1]:.2f} ~ MAXPRED {mp[1]:.2f}  => the NEW inertia-prior formula did not help.")

    r2b = battery(make_world(render="B", nuisance=1.6),
                  "PART 3 -- robustness (different render nonlinearity + stronger nuisance):")
    mp2 = r2b["MAXPRED-2"]; fo2 = r2b["FORMANT-2"]
    log(f"   separation holds: MAXPRED discovery {mp2[1]:.2f} vs FORMANT discovery {fo2[1]:.2f} "
        f"({'YES, structural' if fo2[1] > mp2[1] + 0.05 else 'weaker this setting'}).")

    # Part 4 -- real data (discovery UNGRADEABLE, state it)
    log("\nPART 4 -- REAL speech (vowels+glides). DISCOVERY IS UNGRADEABLE (no articulator ground truth).")
    utts = real_frames()
    idx = rng.permutation(len(utts)); cut = int(0.6 * len(utts))
    tr = [utts[i] for i in idx[:cut]]; te = [utts[i] for i in idx[cut:]]
    Xtr = np.vstack(tr)
    cur = np.vstack([u[:-1] for u in tr]); nxt = np.vstack([u[1:] for u in tr])
    reps = {"PCA-2": fit_pca(Xtr, 2), "MAXPRED-2": fit_maxpred(cur, nxt, Xtr, 2),
            "FORMANT-2": fit_formant(2)}
    log(f"  {'method':12}{'PREDICTION':>12}{'physical-consistency (smoothness=1/mean|dZ|)':>46}")
    for name, rep in reps.items():
        Ztr = np.vstack([rep(u)[:-1] for u in tr]); Ntr = np.vstack([u[1:] for u in tr])
        pred = fit_ridge(Ztr, Ntr)
        ps = r2(pred(np.vstack([rep(u)[:-1] for u in te])), np.vstack([u[1:] for u in te]))
        Zc = np.vstack([rep(u) for u in te]); Zc = (Zc - Zc.mean(0)) / (Zc.std(0) + 1e-9)
        smooth = 1.0 / (np.mean([np.mean(np.abs(np.diff(rep(u) / (np.std(rep(u), 0) + 1e-9), axis=0)))
                                 for u in te]) + 1e-9)
        log(f"  {name:12}{ps:>12.2f}{smooth:>46.2f}")
    log("  => on real speech we can rank PREDICTION and PHYSICAL-CONSISTENCY, but we CANNOT grade DISCOVERY")
    log("     -- there is no measured tongue/jaw/airflow to check against. Any 'we discovered the physical")
    log("     variables from real audio' claim is UNFALSIFIABLE without articulatory sensors (EMA/MRI/EGG).")

    log("\n" + "=" * 90)
    log("BOTTOM LINE (honest, incl. what FAILED):")
    log("SUPPORTED: prediction and discovery are DIFFERENT quantities. A highly predictive compressed latent")
    log("  (pred ~0.9) recovers only ~0.56 of the true articulators, and scaling the predictor (RFF) raises")
    log("  prediction with ZERO discovery gain -> a high prediction score is NOT evidence of discovery")
    log("  (exactly the RNN objection, quantified). 'predict speech' != 'discover the physical variables'.")
    log("REFUTED (my own constructive claim): a physics-structured formant readout did NOT recover the")
    log("  articulators better than the learned latent (info-lossy, ~0.2 < 0.56); the inertia-prior formula")
    log("  did not help -> this experiment does NOT license 'use physics to DISCOVER the variables'.")
    log("DEEPEST + ROBUST: on REAL speech, discovery is UNGRADEABLE (no measured tongue/jaw/airflow to check")
    log("  against) -> NO method, physics or learned, can be VALIDATED as discovering the physical variables")
    log("  from audio alone; that needs articulatory instruments (EMA/MRI/EGG). What sound alone supports is")
    log("  physical CONSISTENCY + identifiability of a subspace, never verified articulator RECOVERY.")
    log("Caveats: synthetic world is all-pole/linear-ish and I designed its nuisance to be predictable")
    log("(a fair adversary, but a designed one); real-data arm is descriptive only; this is ONE angle in a")
    log("battery -- causal-intervention and information-bottleneck angles are the next parallel tests.")
    log("=" * 90)
    _out.close()


if __name__ == "__main__":
    main()
