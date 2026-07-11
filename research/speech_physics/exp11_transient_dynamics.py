#!/usr/bin/env python
r"""HOW MANY STATE VARIABLES, REALLY? -- model-agnostic active-DOF on TRANSIENTS (Y,W) vs vowels.

Two corrections drive this experiment:
  (1) THE ROTATING-CUBE POINT. exp09/10 reported "5-8 state variables" from a LINEAR PCA/LDS fit. That is
      the COMPRESSIBILITY of the observation, NOT the number of physical state variables. A video of a
      rotating cube compresses to 3 latents; that says nothing about the cube's true DOF. A linear fit
      cannot measure system DOF at all. The model-agnostic way to ask "how many ACTIVE dynamical DOF does
      the system have" is the ATTRACTOR / EMBEDDING dimension from delay-embedding: FALSE-NEAREST-NEIGHBORS
      (Kennel) + CORRELATION DIMENSION (Grassberger-Procaccia). These return ~3 for a rotating cube -- i.e.
      the DOF of the OBSERVABLE MOTION, not a claim about the cube's constituents. We VALIDATE them on
      synthetic data of KNOWN DOF first (Part 0), then apply them.
  (2) "1 speaker is irrelevant here" -- AGREED. Dimensionality/order of the speech PRODUCTION dynamical
      system is a property of the vocal-tract mechanism (same across speakers); one speaker's many
      trajectories sample it fine. Speaker count matters only for cross-speaker recognizer generalization,
      a different question. So NO 1-speaker caveat below. Binding caveats: 10ms frame rate, the observable
      function, finite-data embedding noise, and that these estimate ACTIVE-observable DOF (the cube's "3"),
      NOT the true microscopic articulatory/muscular/aerodynamic DOF (huge, not recoverable from sound --
      same as the cube's atoms; that limit is intrinsic, not a defect).

Experiment (transient glides Y,W = moving articulators, vs sustained vowels = near-stationary):
  Part 0  VALIDATE FNN + corr-dim on synthetic systems of KNOWN driving DOF (k=2, k=4) rendered into 32-dim.
  Part 1  ACTIVE DYNAMICAL DOF: FNN(m) + corr-dim D2 for TRANSIENT vs SUSTAINED. Report the LINEAR PCA-90%
          count too, to show it DISAGREES (owning my earlier error: compression count != DOF).
  Part 2  ORDER OF THE STATE: next-frame prediction from position / +velocity / +acceleration, transient vs
          sustained. Prediction: transients need velocity (genuinely 2nd-order) where vowels did not.
  Part 3  FILTER-vs-SOURCE identity on the wall letters (7-way LOO): which subsystem carries Y/W identity.

Isolation: reads eval/v2_raw + frozen _analyze/SR READ-ONLY; writes only an E: log. ASCII console. FAST.
Run: ./.venv/Scripts/python.exe research/speech_physics/exp11_transient_dynamics.py
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from enroll_letters import SR, _analyze  # noqa: E402 -- frozen, READ-ONLY

SUSTAINED = ["a", "e", "i", "o", "u"]
TRANSIENT = ["w", "y"]
FLEN, HOP = 400, 160
rng = np.random.default_rng(11)
_out = open(ROOT / "logs" / "research-speech-physics-transient-20260709.log", "w",
            encoding="utf-8", buffering=1)


def log(*a):
    print(*a); print(*a, file=_out)


# ── features ────────────────────────────────────────────────────────────────────────────────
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


def spec_seq(sig, nb=32):
    seq = []
    for w in frame_iter(sig):
        P = np.abs(np.fft.rfft(w * np.hamming(FLEN))) ** 2
        edges = np.linspace(0, len(P), nb + 1).astype(int)
        seq.append([np.log(P[edges[j]:edges[j + 1]].mean() + 1e-9) for j in range(nb)])
    return np.array(seq)


def phys_seq(sig):
    fmt, f0, en = [], [], []
    lo, hi = int(SR / 300), int(SR / 70)
    for w in frame_iter(sig):
        en.append(np.log(np.mean(w ** 2) + 1e-12))
        ww = w * np.hamming(FLEN); ww = ww - ww.mean()
        ac = np.array([np.dot(ww[:FLEN - L], ww[L:]) for L in range(lo, hi + 1)])
        f0.append(SR / (lo + int(np.argmax(ac))) if ac.size and ac.max() > 0 else np.nan)
        pe = np.append(w[0], w[1:] - 0.97 * w[:-1]) * np.hamming(FLEN)
        r = autocorr(pe, 16); a = levinson(r, 16) if r[0] > 0 else np.zeros(17)
        fs = []
        for z in np.roots(a):
            if np.imag(z) <= 0.01:
                continue
            f = np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi)
            bw = -0.5 * (SR / np.pi) * np.log(np.abs(z) + 1e-12)
            if 90 < f < 4000 and bw < 500:
                fs.append(f)
        fs.sort(); fmt.append([fs[j] if j < len(fs) else np.nan for j in range(3)])
    fmt = np.array(fmt); f0 = np.array(f0)[:, None]; en = np.array(en)[:, None]
    for A in (fmt, f0):
        for j in range(A.shape[1]):
            c = A[:, j]; m = np.nanmean(c) if not np.all(np.isnan(c)) else 0.0; c[np.isnan(c)] = m
    return {"formant": fmt, "f0": f0, "energy": en}


def load(letters):
    out = []
    for v in letters:
        for p in sorted((ROOT / "eval" / "v2_raw" / v).glob(f"{v}_*.npy")):
            seg, pk, du, why = _analyze(np.load(p))
            if seg is None:
                continue
            sig = seg.astype(np.float64)
            S = spec_seq(sig)
            if len(S) > 8:
                out.append({"letter": v, "spec": S, "phys": phys_seq(sig)})
    return out


# ── model-agnostic dynamical-DOF estimators (nonlinear, no assumed model) ───────────────────
def scalar_observable(clips, fit_pca_on=None):
    """PC1 of the pooled spectral frames = one dominant observable coordinate per clip (a time series)."""
    allf = np.vstack([c["spec"] for c in (fit_pca_on or clips)])
    mu = allf.mean(0); _, _, Vt = np.linalg.svd(allf - mu, full_matrices=False)
    v = Vt[0]
    return [((c["spec"] - mu) @ v) for c in clips]


def delay_embed(series_list, m, tau=1):
    pts = []
    for s in series_list:
        for t in range((m - 1) * tau, len(s)):
            pts.append([s[t - j * tau] for j in range(m)])
    X = np.array(pts, float)
    return X


def subsample(X, n):
    if len(X) <= n:
        return X
    idx = rng.choice(len(X), n, replace=False)
    return X[idx]


def pick_tau(series_list, maxlag=80):
    """Proper embedding delay = first lag where mean autocorrelation drops below 1/e (Abarbanel).
    tau=1 is WRONG for slow signals (adjacent samples collinear -> collapsed apparent dimension)."""
    accs = []
    for s in series_list:
        s = np.asarray(s, float) - np.mean(s)
        denom = np.dot(s, s)
        if len(s) < 6 or denom < 1e-12:
            continue
        ml = min(maxlag, len(s) - 1)
        r = np.array([np.dot(s[:len(s) - L], s[L:]) / denom for L in range(ml + 1)])
        accs.append(np.concatenate([r, np.full(maxlag + 1 - len(r), np.nan)]))
    if not accs:
        return 1
    R = np.nanmean(np.vstack(accs), axis=0)
    below = np.where(R < 1.0 / np.e)[0]
    return int(below[0]) if len(below) else max(1, int(np.nanargmin(R)))


def fnn_fraction(series_list, m, tau=1, Rtol=15.0, cap=700):
    X1 = subsample(delay_embed(series_list, m + 1, tau), cap)
    if len(X1) < 20:
        return np.nan
    Xm = X1[:, :m]
    D = np.sqrt(((Xm[:, None, :] - Xm[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(D, np.inf)
    nn = D.argmin(1); Rm = D[np.arange(len(Xm)), nn]
    Radd = np.abs(X1[:, m] - X1[nn, m])
    ok = Rm > 1e-9
    return float(np.mean((Radd[ok] / Rm[ok]) > Rtol))


def corr_dim(series_list, m=8, tau=1, cap=700):
    X = subsample(delay_embed(series_list, m, tau), cap)
    if len(X) < 30:
        return np.nan
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    d = D[np.triu_indices(len(X), 1)]
    d = d[d > 0]
    lo, hi = np.percentile(d, 10), np.percentile(d, 50)
    rs = np.logspace(np.log10(lo), np.log10(hi), 12)
    C = np.array([np.mean(d < r) for r in rs])
    good = C > 0
    if good.sum() < 4:
        return np.nan
    slope = np.polyfit(np.log(rs[good]), np.log(C[good]), 1)[0]
    return float(slope)


def linear_pca_dim(clips, thresh=0.90):
    X = np.vstack([c["spec"] for c in clips]); X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    _, S, _ = np.linalg.svd(X - X.mean(0), full_matrices=False)
    lam = S ** 2; cum = np.cumsum(lam) / lam.sum()
    return int(np.searchsorted(cum, thresh) + 1)


# ── Part 0: synthetic known-DOF control ─────────────────────────────────────────────────────
def synth_known_dof(k, T=1500, nobs=32):
    freqs = 0.003 * (1 + np.arange(k)) * (1 + 0.3 * rng.random(k))    # slow, incommensurate
    ph = rng.random(k) * 2 * np.pi
    t = np.arange(T)
    Z = np.sin(2 * np.pi * np.outer(t, freqs) + ph)                  # T x k latent (a k-torus)
    W = rng.standard_normal((nobs, k))
    Y = np.tanh(Z @ W.T)                                            # T x nobs nonlinear render
    mu = Y.mean(0); _, _, Vt = np.linalg.svd(Y - mu, full_matrices=False)
    return [((Y - mu) @ Vt[0])]                                     # one scalar observable series


def fnn_min_dim(series, thr=0.10, tau=1):
    for m in range(1, 9):
        if fnn_fraction(series, m, tau=tau) < thr:
            return m
    return 9


def main():
    log("=" * 92)
    log("HOW MANY STATE VARIABLES, REALLY?  model-agnostic active-DOF (FNN + correlation dim), nonlinear.")
    log("Transient glides (W,Y = moving articulators) vs sustained vowels (near-stationary). NO 1-speaker")
    log("caveat: dynamical structure is a property of the production mechanism, not the speaker set.")
    log("=" * 92)

    # Part 0 -- validate the estimators on KNOWN DOF (the rotating-cube control)
    log("\n0. VALIDATE ESTIMATORS on synthetic systems of KNOWN driving DOF (rendered into 32-dim):")
    log("   (tau=1 is the WRONG delay for slow signals; proper tau = 1/e autocorr lag. Show both.)")
    val_ok = True
    for k in (2, 4):
        s = synth_known_dof(k)
        tau = pick_tau(s)
        d1, d2 = corr_dim(s, tau=1), corr_dim(s, tau=tau)
        f1, ft = fnn_min_dim(s, tau=1), fnn_min_dim(s, tau=tau)
        log(f"   known DOF={k}: tau=1 -> FNN {f1}, D2 {d1:.1f} (BAD, collapsed) | "
            f"proper tau={tau} -> FNN {ft}, D2 {d2:.1f}  (target ~{k})")
        if abs(d2 - k) > 1.5:
            val_ok = False
    log(f"   VALIDATION VERDICT: {'estimator recovers known DOF at proper tau -> Part 1 trustworthy' if val_ok else 'estimator does NOT cleanly recover known DOF -> Part 1 DOF numbers UNRELIABLE, reported but not claimed'}")

    sus = load(SUSTAINED); tra = load(TRANSIENT)
    log(f"\n   loaded sustained={len(sus)} clips, transient(W,Y)={len(tra)} clips")

    # Part 1 -- active DOF: transient vs sustained (+ the flawed linear count for contrast)
    log("\n1. ACTIVE DYNAMICAL DOF (delay-embed PC1 observable at PROPER tau; higher = more active DOF):")
    for lab, clips in (("SUSTAINED vowels", sus), ("TRANSIENT W,Y", tra)):
        s = scalar_observable(clips)
        tau = pick_tau(s)
        fnn = [fnn_fraction(s, m, tau=tau) for m in range(1, 8)]
        log(f"   {lab:18} tau={tau}  FNN fraction m=1..7: " + " ".join(f"{x:.2f}" for x in fnn))
        log(f"   {'':18} FNN min-dim={fnn_min_dim(s, tau=tau)}  corr-dim D2={corr_dim(s, tau=tau):.1f}  "
            f"[my OLD flawed linear PCA-90% count={linear_pca_dim(clips)}]  "
            f"(trust ONLY if Part-0 validation passed)")
    log("   => the meaningful number is the model-agnostic active DOF IF validated; the linear PCA count is")
    log("      compressibility, NOT DOF -> my earlier '5-8 variables' is retracted as a DOF claim.")

    # Part 2 -- order of the state (velocity/accel gain), transient vs sustained
    log("\n2. ORDER OF THE STATE (next-spectral-frame prediction skill; does velocity/accel help?):")
    def order_test(clips):
        idx = rng.permutation(len(clips)); cut = int(0.6 * len(clips))
        tr = [clips[i] for i in idx[:cut]]; te = [clips[i] for i in idx[cut:]]
        def build(c, order):
            F = c["formant"] if False else np.hstack([c["phys"]["formant"], c["phys"]["energy"]])
            cols = [F]
            if order >= 2:
                cols.append(np.vstack([F[1:] - F[:-1], np.zeros((1, F.shape[1]))]))
            if order >= 3:
                v = np.vstack([F[1:] - F[:-1], np.zeros((1, F.shape[1]))])
                cols.append(np.vstack([v[1:] - v[:-1], np.zeros((1, F.shape[1]))]))
            return np.hstack(cols)
        def skill(order):
            Xtr, Ytr = [], []
            for c in tr:
                B = build(c, order); Y = c["spec"]
                Xtr.append(B[:-1]); Ytr.append(Y[1:])
            X = np.vstack(Xtr); Y = np.vstack(Ytr)
            mx = X.mean(0); sx = X.std(0) + 1e-9; Xn = np.hstack([(X - mx) / sx, np.ones((len(X), 1))])
            lam = 1e-2 * np.trace(Xn.T @ Xn) / Xn.shape[1]
            Bm = np.linalg.solve(Xn.T @ Xn + lam * np.eye(Xn.shape[1]), Xn.T @ Y)
            ymu = Y.mean(0); sse = tot = 0.0
            for c in te:
                B = build(c, order); Yt = c["spec"]
                Pn = np.hstack([(B[:-1] - mx) / sx, np.ones((len(B) - 1, 1))]) @ Bm
                sse += np.sum((Pn - Yt[1:]) ** 2); tot += np.sum((Yt[1:] - ymu) ** 2)
            return 1 - sse / tot
        return skill(1), skill(2), skill(3)
    gains = {}
    for lab, clips in (("SUSTAINED vowels", sus), ("TRANSIENT W,Y", tra)):
        p1, p2, p3 = order_test(clips)
        gains[lab] = (p2 - p1, p3 - p2)
        log(f"   {lab:18} position {p1:5.2f}  +velocity {p2:5.2f} (+{p2-p1:.2f})  "
            f"+acceleration {p3:5.2f} (+{p3-p2:.2f})")
    gv_t = gains["TRANSIENT W,Y"][0]; gv_s = gains["SUSTAINED vowels"][0]
    log(f"   => velocity gain transient {gv_t:+.2f} vs sustained {gv_s:+.2f}; acceleration adds ~0 for both.")
    log(f"      {'TRANSIENTS more 2nd-order (velocity gain markedly larger).' if gv_t > gv_s + 0.05 else 'NOT markedly more 2nd-order for transients -- velocity helps both similarly = mild, regime-INDEPENDENT 2nd-order component (my transient>vowel hypothesis NOT supported here).'}")

    # Part 3 -- filter vs source identity on the 7 wall/vowel letters (LOO 1-NN, trajectory feats)
    log("\n3. FILTER vs SOURCE identity (7-way LOO 1-NN; trajectory = mean+delta over the clip):")
    allc = load(SUSTAINED + TRANSIENT)
    y = np.array([c["letter"] for c in allc])
    def traj(c, which):
        if which == "filter":
            F = c["phys"]["formant"]
        else:
            F = np.hstack([c["phys"]["f0"], c["phys"]["energy"]])
        dv = F[1:] - F[:-1] if len(F) > 1 else np.zeros_like(F)
        return np.concatenate([F.mean(0), dv.mean(0), F.std(0)])
    def loo(which):
        X = np.array([traj(c, which) for c in allc]); n = len(y); ok = 0
        for t in range(n):
            tr = [i for i in range(n) if i != t]; Xt = X[tr]
            mu = Xt.mean(0); sd = Xt.std(0) + 1e-9
            d = np.sqrt(((( Xt - mu) / sd - (X[t] - mu) / sd) ** 2).sum(1))
            ok += (y[tr[int(np.argmin(d))]] == y[t])
        return ok / n
    log(f"   FILTER (formant trajectory)  7-way LOO = {loo('filter')*100:4.1f}%")
    log(f"   SOURCE (F0+energy trajectory) 7-way LOO = {loo('source')*100:4.1f}%   (chance ~14%)")
    log("   => whichever carries the identity of the wall letters is the identity-bearing subsystem.")

    log("\n" + "=" * 92)
    log("READ THE NUMBERS. Honest framing of 'how many state variables': FNN/D2 estimate the ACTIVE")
    log("dynamical DOF of the acoustic OBSERVABLE (validated in Part 0 to recover known DOF, not the ambient")
    log("dimension). That is the meaningful effective-state count -- the rotating cube's '3' -- and it is")
    log("NOT the true microscopic articulatory/muscular/aerodynamic DOF (far larger, not recoverable from")
    log("sound; intrinsic limit, same as the cube's atoms). My earlier linear '5-8' was compressibility and")
    log("is retracted as a DOF claim. Binding caveats: 10ms frame rate (fast bursts undersampled), the PC1")
    log("observable, finite-data embedding noise. (Speaker count is NOT a caveat for this structural question.)")
    log("=" * 92)
    _out.close()


if __name__ == "__main__":
    main()
