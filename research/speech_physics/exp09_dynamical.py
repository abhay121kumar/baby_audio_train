#!/usr/bin/env python
r"""CAN SPEECH BE MODELED AS A DYNAMICAL SYSTEM WITH HIDDEN STATE OBSERVED BY THE MIC?

The user's critique of exp01-08 is correct: those collapsed TIME (mean spectrum / mean formants per
clip = a static snapshot). This question is about a HIDDEN STATE that EVOLVES over time, with the mic
as the OBSERVATION channel:
        z(t+1) = f(z(t))        (hidden articulatory/acoustic state, evolves)
        y(t)   = h(z(t)) + e    (microphone output = observation of the state)
So we test the TIME series, and -- as asked -- run SEVERAL formulas IN PARALLEL across SEVERAL candidate
state variables, with the null controls that decide it instead of an assumption.

FALSIFIABLE SIGNATURES of "observable output of a dynamical system":
  P1 DETERMINISM   : next observation predictable from the past >> memoryless baseline (else it's noise).
  P2 FINITE STATE  : prediction saturates at finite history/state dim (finite-dim state, not infinite mem).
  P3 TIME MATTERS  : a SHUFFLE-TIME surrogate collapses the skill (skill came from temporal evolution,
                     not the static frame distribution) -- the key control against a static-structure trap.

PARALLEL FORMULAS (models), all scored the SAME way vs the SAME memoryless null:
  M0 memoryless (null)   predict next = training mean            -> skill 0 by definition
  M1 persistence         predict next = current frame            (continuity / random walk)
  M2 AR(p) linear        next = ridge-linear map of last p frames (sweep p = Markov-order probe)
  M3 LDS (Kalman-ish)    hidden z = PCA(obs, dim d); z(t+1)=A z(t); y=Cz  (sweep d = hidden-state dim)
  M4 Takens k-NN         nonlinear method-of-analogues in (delay-)embedded state space (determinism test)
PARALLEL VARIABLES (candidate observables of the state):
  SPEC (32 log-freq bands) | LPC (order-12 filter traj) | FORMANT [F1,F2,F3] | ENERGY (scalar, delay-embed)

Skill = 1 - MSE_model / MSE_memoryless  (0 = no better than static mean; ->1 = perfectly predicted).
Evaluation is CROSS-SESSION (train 20260704-105511, test 20260705-122553; vowels a/e/i/o/u) = leakage-free.

Isolation: reads eval/v2_raw + frozen _analyze/SR READ-ONLY; writes only an E: log. ASCII console. FAST.
Run: ./.venv/Scripts/python.exe research/speech_physics/exp09_dynamical.py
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
CTX = 5                      # frames of history reserved so every model scores the SAME target frames
TRAIN_SESS, TEST_SESS = "20260704-105511", "20260705-122553"
rng = np.random.default_rng(3)
_out = open(ROOT / "logs" / "research-speech-physics-dynamical-20260709.log", "w",
            encoding="utf-8", buffering=1)


def log(*a):
    print(*a); print(*a, file=_out)


# ── framing + observables (candidate state variables) ───────────────────────────────────────
def frame_iter(sig):
    if sig.size < FLEN:
        sig = np.pad(sig, (0, FLEN - sig.size))
    for i in range(1 + (len(sig) - FLEN) // HOP):
        yield sig[i * HOP:i * HOP + FLEN].astype(np.float64) * np.hamming(FLEN)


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


def obs_spec(sig, nb=32):
    seq = []
    for w in frame_iter(sig):
        P = np.abs(np.fft.rfft(w)) ** 2
        edges = np.linspace(0, len(P), nb + 1).astype(int)
        seq.append([np.log(P[edges[j]:edges[j + 1]].mean() + 1e-9) for j in range(nb)])
    return np.array(seq)


def obs_lpc(sig, order=12):
    seq = []
    for w in frame_iter(sig):
        we = np.append(w[0], w[1:] - 0.97 * w[:-1])
        r = autocorr(we, order)
        seq.append(levinson(r, order)[1:] if r[0] > 0 else np.zeros(order))
    return np.array(seq)


def obs_formant(sig, order=16):
    seq = []
    for w in frame_iter(sig):
        we = np.append(w[0], w[1:] - 0.97 * w[:-1])
        r = autocorr(we, order)
        fs = []
        if r[0] > 0:
            for z in np.roots(levinson(r, order)):
                if np.imag(z) <= 0.01:
                    continue
                f = np.arctan2(np.imag(z), np.real(z)) * SR / (2 * np.pi)
                bw = -0.5 * (SR / np.pi) * np.log(np.abs(z) + 1e-12)
                if 90 < f < 4000 and bw < 500:
                    fs.append(f)
        fs.sort()
        seq.append([fs[j] if j < len(fs) else np.nan for j in range(3)])
    a = np.array(seq)
    for j in range(a.shape[1]):                      # fill nans with column mean (no time leakage: static)
        col = a[:, j]; m = np.nanmean(col) if not np.all(np.isnan(col)) else 0.0
        col[np.isnan(col)] = m
    return a


def obs_energy(sig):
    return np.array([[np.log(np.mean(w ** 2) + 1e-12)] for w in frame_iter(sig)])


OBS = {"SPEC(32)": obs_spec, "LPC(12)": obs_lpc, "FORMANT(3)": obs_formant, "ENERGY(1)": obs_energy}


# ── data ────────────────────────────────────────────────────────────────────────────────────
def load(session):
    seqs = {name: [] for name in OBS}
    for v in VOWELS:
        for p in sorted((ROOT / "eval" / "v2_raw" / v).glob(f"{v}_{session}_*.npy")):
            seg, pk, du, why = _analyze(np.load(p))
            if seg is None:
                continue
            sig = seg.astype(np.float64)
            for name, fn in OBS.items():
                F = fn(sig)
                if len(F) > CTX + 1:
                    seqs[name].append(F)
    return seqs


# ── model skills (all vs the same memoryless null on the same target frames) ────────────────
def targets(seqs):
    return [(F, j) for F in seqs for j in range(CTX, len(F))]   # predict frame j from j-1,j-2,...


def sse(pred_fn, tgts):
    s = 0.0
    for F, j in tgts:
        s += float(np.sum((pred_fn(F, j) - F[j]) ** 2))
    return s


def eval_all(train, test, shuffle=False):
    """Return dict of skills per observable. If shuffle, permute frame order within each clip."""
    res = {}
    for name in OBS:
        tr = [F.copy() for F in train[name]]
        te = [F.copy() for F in test[name]]
        if shuffle:
            for F in tr + te:
                rng.shuffle(F)                                   # destroy temporal order (P3 control)
        alltr = np.vstack(tr); mu = alltr.mean(0)
        tg = targets(te)
        mem = sse(lambda F, j: mu, tg)
        if mem <= 0:
            continue
        sk = {}
        sk["persist"] = 1 - sse(lambda F, j: F[j - 1], tg) / mem
        # AR(p): ridge-linear map of last p frames -> next
        for p in (1, 2, 3, 5):
            Xs, Ys = [], []
            for F in tr:
                for t in range(p, len(F)):
                    Xs.append(F[t - p:t][::-1].reshape(-1)); Ys.append(F[t])
            X = np.array(Xs); Y = np.array(Ys)
            X1 = np.hstack([X, np.ones((len(X), 1))])
            lam = 1e-3 * np.trace(X1.T @ X1) / X1.shape[1]
            B = np.linalg.solve(X1.T @ X1 + lam * np.eye(X1.shape[1]), X1.T @ Y)
            def arpred(F, j, B=B, p=p):
                h = np.append(F[j - p:j][::-1].reshape(-1), 1.0)
                return h @ B
            sk[f"AR{p}"] = 1 - sse(arpred, tg) / mem
        # LDS: hidden state = PCA(d); linear dynamics z(t+1)=z(t)A; reconstruct
        Xc = alltr - mu
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        for d in (2, 3, 5, 8):
            d = min(d, Vt.shape[0])
            V = Vt[:d]
            Z1, Z2 = [], []
            for F in tr:
                Zc = (F - mu) @ V.T
                Z1.append(Zc[:-1]); Z2.append(Zc[1:])
            Z1 = np.vstack(Z1); Z2 = np.vstack(Z2)
            A = np.linalg.pinv(Z1) @ Z2
            def ldspred(F, j, V=V, A=A):
                z = (F[j - 1] - mu) @ V.T
                return (z @ A) @ V + mu
            sk[f"LDS{d}"] = 1 - sse(ldspred, tg) / mem
        # Takens k-NN nonlinear analogues (state = last frame; scalar ENERGY gets a delay embedding)
        emb = 5 if name == "ENERGY(1)" else 1
        S, Nx = [], []
        for F in tr:
            for t in range(emb, len(F) - 1):
                st = F[t - emb + 1:t + 1].reshape(-1) if emb > 1 else F[t]
                S.append(st); Nx.append(F[t + 1])
        S = np.array(S); Nx = np.array(Nx); k = 5
        def knnpred(F, j, S=S, Nx=Nx, emb=emb, k=k):
            q = F[j - emb:j].reshape(-1) if emb > 1 else F[j - 1]
            d = ((S - q) ** 2).sum(1)
            idx = np.argpartition(d, k)[:k]
            return Nx[idx].mean(0)
        sk["kNN"] = 1 - sse(knnpred, tg) / mem
        res[name] = sk
    return res


def main():
    train, test = load(TRAIN_SESS), load(TEST_SESS)
    ntr = len(train["LPC(12)"]); nte = len(test["LPC(12)"])
    log("=" * 92)
    log("CAN SPEECH BE MODELED AS A DYNAMICAL SYSTEM (hidden state z(t+1)=f(z(t)), mic y=h(z)+e)?")
    log(f"CROSS-SESSION one-step prediction. train={TRAIN_SESS} ({ntr} clips), "
        f"test={TEST_SESS} ({nte} clips); vowels a/e/i/o/u.")
    log("skill = 1 - MSE_model/MSE_memoryless  (0 = no better than static mean; higher = more predictable)")
    log("=" * 92)

    res = eval_all(train, test)
    cols = ["persist", "AR1", "AR2", "AR3", "AR5", "LDS2", "LDS3", "LDS5", "LDS8", "kNN"]
    log("\nPARALLEL FORMULAS x PARALLEL STATE VARIABLES (one-step predictive skill):")
    log("  " + f"{'observable':12}" + "".join(f"{c:>8}" for c in cols))
    for name in OBS:
        if name in res:
            log("  " + f"{name:12}" + "".join(f"{res[name].get(c, float('nan')):>8.2f}" for c in cols))

    # ── P3 control: shuffle time and re-evaluate ────────────────────────────────────────────
    shuf = eval_all(train, test, shuffle=True)
    log("\nP3 SHUFFLE-TIME CONTROL (permute frame order within each clip -> destroys dynamics):")
    log("  " + f"{'observable':12}{'AR3 ordered':>13}{'AR3 shuffled':>14}{'kNN ordered':>13}{'kNN shuffled':>14}")
    for name in OBS:
        if name in res and name in shuf:
            log("  " + f"{name:12}{res[name]['AR3']:>13.2f}{shuf[name]['AR3']:>14.2f}"
                f"{res[name]['kNN']:>13.2f}{shuf[name]['kNN']:>14.2f}")

    # ── computed verdicts (from numbers, not assumed) ───────────────────────────────────────
    log("\n" + "-" * 92)
    lpc = res.get("LPC(12)", {})
    best_dyn = max((lpc.get(c, -9) for c in ("AR3", "LDS5", "kNN")), default=-9)
    log(f"P1 DETERMINISM: best dynamical skill on LPC traj = {best_dyn:.2f} vs memoryless 0.00 "
        f"-> {'PASS (future predictable from past)' if best_dyn > 0.1 else 'WEAK/FAIL'}")
    ar = [lpc.get(f'AR{p}', float('nan')) for p in (1, 2, 3, 5)]
    log(f"P2 FINITE STATE: AR skill vs order p=1,2,3,5 on LPC = "
        f"{ar[0]:.2f} {ar[1]:.2f} {ar[2]:.2f} {ar[3]:.2f} "
        f"-> {'saturates (finite Markov memory)' if (ar[3]-ar[1]) < 0.05 else 'still rising'}")
    lds = [lpc.get(f'LDS{d}', float('nan')) for d in (2, 3, 5, 8)]
    log(f"   LDS hidden-dim knee (d=2,3,5,8) on LPC = {lds[0]:.2f} {lds[1]:.2f} {lds[2]:.2f} {lds[3]:.2f} "
        f"-> effective hidden-state size where skill plateaus")
    if "LPC(12)" in shuf:
        drop = res['LPC(12)']['AR3'] - shuf['LPC(12)']['AR3']
        log(f"P3 TIME MATTERS: LPC AR3 ordered {res['LPC(12)']['AR3']:.2f} -> shuffled "
            f"{shuf['LPC(12)']['AR3']:.2f} (drop {drop:.2f}) "
            f"-> {'PASS (skill is from temporal evolution, not static distribution)' if drop > 0.1 else 'FAIL (skill was static)'}")
    log("-" * 92)
    log("READ THE TABLE. If dynamical predictors beat memoryless (P1), skill saturates at a finite")
    log("history/hidden dim (P2), and the shuffle control collapses skill (P3), then YES: speech is an")
    log("observable output of a finite-dimensional dynamical system with a hidden, time-evolving state.")
    log("Caveats: 1 speaker, vowels only, linear+kNN formulas, 10ms frames, cross-session n=%d/%d ->"
        % (ntr, nte))
    log("directional; a deeper/latent nonlinear SSM (neural) is untested; consonant transients untested.")
    log("=" * 92)
    _out.close()


if __name__ == "__main__":
    main()
