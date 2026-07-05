#!/usr/bin/env python
r"""SMALL PHYSICS TEST (user hypothesis, 2026-07-05): does a SOURCE-FILTER / FORMANT representation
separate Y from I better than MFCC on the SAME raw audio? Writes logs/formant-probe-<one>.log (E:).

Physics: "why"=/w/+/aɪ/ has a LIP-ROUNDED onset -> LOW F2 rising sharply (glide); "eye"=/aɪ/ opens
without the rounded onset -> higher/flatter F2 start. Formants = vocal-tract RESONANCES (the physical
"why" behind the wave), computed by LPC (source-filter model) — not generic spectral statistics.

Compares, on the 2 captured sessions (leakage-free cross-session split):
  MFCC (mean-pooled 24d, the current representation)  vs  FORMANT features (F1/F2/F3 + F2-onset + slope)
Metrics: silhouette (Y|I separation as whole classes) + cross-session 1-NN accuracy.
Isolated, offline, frozen engine untouched. Pure-numpy LPC (Levinson-Durbin + polynomial roots)."""
from __future__ import annotations

import pathlib
import sys
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from enroll_letters import SR, _analyze  # noqa: E402 -- frozen trim, READ-ONLY
from core.dto import UtteranceDTO  # noqa: E402
from infrastructure.acoustic import MfccDtwMatcher, _FEAT_DIM  # noqa: E402

OUT = open(ROOT / "logs" / "formant-probe-20260705.log", "w", encoding="utf-8", buffering=1)


def log(*a):
    print(*a); print(*a, file=OUT)


matcher = MfccDtwMatcher(use_cmn=False)
NFFT, HOP = 400, 160
LPC_ORDER = 16


def levinson(r, order):
    a = np.zeros(order + 1); a[0] = 1.0
    e = r[0]
    if e <= 0:
        return a
    for i in range(1, order + 1):
        acc = r[i] + sum(a[j] * r[i - j] for j in range(1, i))
        k = -acc / e
        a[1:i] = a[1:i] + k * a[1:i][::-1]
        a[i] = k
        e *= (1 - k * k)
        if e <= 0:
            break
    return a


def formants_frame(frame):
    w = frame * np.hamming(len(frame))
    w = np.append(w[0], w[1:] - 0.97 * w[:-1])          # pre-emphasis
    r = np.correlate(w, w, "full")[len(w) - 1:len(w) + LPC_ORDER]
    if r[0] == 0:
        return []
    a = levinson(r, LPC_ORDER)
    roots = np.roots(a)
    roots = roots[np.imag(roots) > 0.01]
    freqs = []
    for rt in roots:
        f = np.arctan2(np.imag(rt), np.real(rt)) * SR / (2 * np.pi)
        bw = -0.5 * (SR / np.pi) * np.log(np.abs(rt) + 1e-12)
        if 90 < f < 4000 and bw < 500:
            freqs.append(f)
    return sorted(freqs)


def formant_features(seg):
    sig = np.asarray(seg, dtype=np.float64)
    if sig.size < NFFT:
        sig = np.pad(sig, (0, NFFT - sig.size))
    n = 1 + (len(sig) - NFFT) // HOP
    F1, F2, F3 = [], [], []
    for i in range(n):
        fs = formants_frame(sig[i * HOP:i * HOP + NFFT])
        F1.append(fs[0] if len(fs) > 0 else np.nan)
        F2.append(fs[1] if len(fs) > 1 else np.nan)
        F3.append(fs[2] if len(fs) > 2 else np.nan)
    F1, F2, F3 = np.array(F1), np.array(F2), np.array(F3)
    k = max(1, n // 3)
    def m(x): return float(np.nanmean(x)) if not np.all(np.isnan(x)) else 0.0
    onsetF2 = m(F2[:k]); midF2 = m(F2[k:2 * k])
    return np.array([m(F1), m(F2), m(F3), onsetF2, midF2 - onsetF2])   # +F2 onset & slope (the glide cue)


def mfcc_pool(seg):
    pcm = (np.asarray(seg, dtype="float32") * 32768.0).astype("int16").tobytes()
    ms = int(len(seg) / SR * 1000)
    blob = matcher.extract_features(UtteranceDTO(uuid.uuid4().hex, pcm, SR, 0, ms, ms))
    return np.frombuffer(blob, dtype="float32").reshape(-1, _FEAT_DIM).mean(0)


def load(session):
    out = []
    for lab in ("y", "i"):
        for p in sorted((ROOT / "eval" / "v2_raw" / lab).glob(f"{lab}_{session}_*.npy")):
            seg, peak, dur, why = _analyze(np.load(p))
            if seg is not None:
                out.append((lab, np.asarray(seg, np.float64)))
    return out


def silhouette(labels, X):
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    ss = []
    for i in range(len(labels)):
        same = [j for j in range(len(labels)) if j != i and labels[j] == labels[i]]
        oth = [j for j in range(len(labels)) if labels[j] != labels[i]]
        a = D[i, same].mean() if same else 0.0
        b = D[i, oth].mean() if oth else 0.0
        ss.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(ss))


def xsession_1nn(trZ, trL, teZ, teL):
    ok = 0
    for q, ql in zip(teZ, teL):
        d = np.sqrt(((trZ - q) ** 2).sum(-1))
        ok += (trL[int(np.argmin(d))] == ql)
    return ok / len(teL)


def zscore(feats):
    A = np.vstack(feats)
    mu, sd = A.mean(0), A.std(0) + 1e-9
    return [(f - mu) / sd for f in feats], mu, sd


def main():
    s1 = load("20260704-000150"); s2 = load("20260704-105511")
    log(f"clips: session1 {len(s1)}  session2 {len(s2)}  (Y/I; leakage-free cross-session)\n")
    for name, featfn in (("MFCC (current, mean-pool 24d)", mfcc_pool),
                         ("FORMANT (F1/F2/F3 + F2-onset + F2-slope)", formant_features)):
        f1 = [featfn(s) for _, s in s1]; l1 = [l for l, _ in s1]
        f2 = [featfn(s) for _, s in s2]; l2 = [l for l, _ in s2]
        # silhouette on the pooled+z-scored set
        allz, mu, sd = zscore(f1 + f2)
        sil = silhouette(l1 + l2, np.vstack(allz))
        # cross-session (train s1 -> test s2, and reverse), z-scored by TRAIN stats
        z1 = [(f - np.vstack(f1).mean(0)) / (np.vstack(f1).std(0) + 1e-9) for f in f1]
        z2t = [(f - np.vstack(f1).mean(0)) / (np.vstack(f1).std(0) + 1e-9) for f in f2]
        acc_12 = xsession_1nn(np.vstack(z1), l1, np.vstack(z2t), l2)
        z2 = [(f - np.vstack(f2).mean(0)) / (np.vstack(f2).std(0) + 1e-9) for f in f2]
        z1t = [(f - np.vstack(f2).mean(0)) / (np.vstack(f2).std(0) + 1e-9) for f in f1]
        acc_21 = xsession_1nn(np.vstack(z2), l2, np.vstack(z1t), l1)
        log(f"{name}")
        log(f"   silhouette(Y|I) = {sil:+.3f}   cross-session 1-NN: s1->s2 {acc_12*100:.0f}%  s2->s1 {acc_21*100:.0f}%\n")
    log("Higher silhouette = classes more separated as wholes (not NN exploiting sub-cluster partners).")
    log("MFCC silhouette baseline from prior diagnostics = 0.126.")
    log("DONE")


if __name__ == "__main__":
    main()
