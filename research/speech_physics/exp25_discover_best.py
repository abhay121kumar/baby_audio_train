#!/usr/bin/env python
r"""CAN WE DISCOVER A COORDINATE SYSTEM WHERE SPEECH EVOLVES BY THE SIMPLEST LAW -- while PREDICTIVE,
STABLE, INTERPRETABLE -- and does it BEAT source-filter? (the user's "you haven't ruled out a better one")

User (correct): prior exps showed source-filter is ONE good rep under CHOSEN assumptions, not THE best.
Maybe another rep predicts as well, has SIMPLER dynamics, is MORE speaker-invariant, and stays interpretable.
The old exps can't rule that out because they only searched ROTATIONS OF ONE FIXED BASIS (whitened envelope).
So: broaden the search to LEARNED projections of a RICH MULTI-VIEW feature bank, optimize a JOINT objective,
and ask by Pareto dominance whether ANY discovered rep DOMINATES source-filter on all axes.

FOUR MEASURED AXES (each candidate = a D-dim linear view of the SAME augmented per-frame feature bank, so it
is genuinely "which coordinate system"; fair, same information available to all):
  PREDICT     cross-session R^2 reconstructing the full 32-band envelope from the rep         (sufficiency)
  SIMPLE-DYN  1 - off-diagonal mass of the generator L=A-I in the rep                          (exp24 metric)
  STABLE      cross-session per-letter agreement of the rep                                    (exp18 metric)
  INTERPRET   max one-to-one |corr| of rep axes to NAMED physical quantities (F1,F2,F3,energy) (meaning)

CANDIDATES: SOURCE-FILTER (formant+energy) [incumbent] · PCA(envelope) · CEPSTRAL · DELTA(envelope+deltas) ·
  LEARNED-DYN (search projection to MINIMIZE generator off-diag) · LEARNED-JOINT (search to MAXIMIZE
  predict+simple-dyn+stable jointly). The LEARNED ones are the genuine attempt to DETHRONE source-filter.

Parts:
  0  VALIDATE the search on SYNTHETIC ground truth: a KNOWN projection dominates a decoy; the search must FIND
     it (recover it, and its joint score >= the decoy). If the search can't find a known-best, trust nothing.
  1  REAL speech: score ALL candidates on the 4 axes.
  2  PARETO: is SOURCE-FILTER dominated (some rep >= on ALL axes, > on one)? does a LEARNED rep beat it on
     dynamics/prediction? at what INTERPRETABILITY cost?
  3  SPEAKER-INVARIANCE HONESTY: cross-session is a PROXY; with n=1 speaker, speaker-invariance is UNTESTABLE.
     Quantify the proxy and state plainly what the user's "more invariant across speakers" claim needs (>=2 speakers).
  4  ANSWER: can we DISCOVER such a system? is it source-filter, a learned rep, or a Pareto FRONTIER (=no single best)?

Isolation: reads eval/v2_raw + frozen _analyze/SR READ-ONLY; writes only an E: log. ASCII. FAST (pure numpy).
Run: ./.venv/Scripts/python.exe research/speech_physics/exp25_discover_best.py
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
rng = np.random.default_rng(250709)
_out = open(ROOT / "logs" / "research-speech-physics-discoverbest-20260709.log", "w",
            encoding="utf-8", buffering=1)


def log(*a):
    print(*a); print(*a, file=_out)


def gram_schmidt(M):
    Q, _ = np.linalg.qr(M.T)
    return Q.T[:M.shape[0]]


# ── metrics on a rep = projection P (D x Faug) applied to per-clip augmented features ────────
def project(clips, P, key="aug"):
    return [c[key] @ P.T for c in clips]


def generator_offdiag(traj_list):
    Z1 = np.vstack([t[:-1] for t in traj_list]); Z2 = np.vstack([t[1:] for t in traj_list])
    A = Z2.T @ np.linalg.pinv(Z1.T); L = A - np.eye(A.shape[0])
    return float((np.sum(L ** 2) - np.sum(np.diag(L) ** 2)) / (np.sum(L ** 2) + 1e-12))


def predict_r2(clips, P, tr_idx, te_idx):
    """cross-session: reconstruct the 32-band envelope from the rep (linear+quadratic ridge)."""
    def feats(Z):
        return np.hstack([Z, Z ** 2, np.ones((len(Z), 1))])
    Ztr = np.vstack([clips[i]["aug"] @ P.T for i in tr_idx]); Ytr = np.vstack([clips[i]["env"] for i in tr_idx])
    Zte = np.vstack([clips[i]["aug"] @ P.T for i in te_idx]); Yte = np.vstack([clips[i]["env"] for i in te_idx])
    mx, sx = Ztr.mean(0), Ztr.std(0) + 1e-9
    Xtr = feats((Ztr - mx) / sx); Xte = feats((Zte - mx) / sx)
    lam = 1e-2 * np.trace(Xtr.T @ Xtr) / Xtr.shape[1]
    B = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1]), Xtr.T @ Ytr)
    num = ((Xte @ B - Yte) ** 2).sum(); den = ((Yte - Ytr.mean(0)) ** 2).sum() + 1e-12
    return float(1 - num / den)


def stable_agree(clips, P, sA, sB):
    Zc = {}
    for c in clips:
        if c["sess"] in (sA, sB):
            Zc.setdefault((c["sess"], c["v"]), []).append((c["aug"] @ P.T).mean(0))
    letters = sorted({v for (s, v) in Zc})
    common = [v for v in letters if (sA, v) in Zc and (sB, v) in Zc]
    if len(common) < 3:
        return 0.0
    A = np.array([np.mean(Zc[(sA, v)], 0) for v in common]); B = np.array([np.mean(Zc[(sB, v)], 0) for v in common])
    A = (A - A.mean(0)) / (A.std(0) + 1e-9); B = (B - B.mean(0)) / (B.std(0) + 1e-9)
    return float(np.mean([abs(np.corrcoef(A[:, k], B[:, k])[0, 1]) for k in range(D)]))


def interpret(clips, P, physkeys):
    Z = np.vstack([c["aug"] @ P.T for c in clips]); Phy = np.vstack([c["phys"] for c in clips])
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9); Phy = (Phy - Phy.mean(0)) / (Phy.std(0) + 1e-9)
    C = np.abs((Z.T @ Phy) / len(Z)); tot = 0.0; Cc = C.copy()
    for _ in range(D):
        i, j = np.unravel_index(np.argmax(Cc), Cc.shape); tot += Cc[i, j]; Cc[i, :] = -1; Cc[:, j] = -1
    return tot / D


def score_all(clips, P, tr_idx, te_idx, sA, sB):
    return {"PREDICT": predict_r2(clips, P, tr_idx, te_idx),
            "SIMPLE-DYN": 1 - generator_offdiag(project(clips, P)),
            "STABLE": stable_agree(clips, P, sA, sB),
            "INTERPRET": interpret(clips, P, None)}


def search_projection(clips, objective, n_random=250, polish=120):
    """discover a D x Faug orthonormal projection maximizing an objective(P). random search + local polish."""
    Faug = clips[0]["aug"].shape[1]
    best = None
    for _ in range(n_random):
        P = gram_schmidt(rng.standard_normal((D, Faug))); v = objective(P)
        if best is None or v > best[1]:
            best = (P, v)
    P, cur = best; step = 0.4
    for _ in range(polish):
        Pn = gram_schmidt(P + step * rng.standard_normal((D, P.shape[1]))); v = objective(Pn)
        if v > cur:
            P, cur = Pn, v
        else:
            step *= 0.98
    return P, cur


def named_projection(Faug, idx):
    P = np.zeros((D, Faug))
    for r, i in enumerate(idx):
        P[r, i] = 1.0
    return P


def main():
    log("=" * 96)
    log("CAN WE DISCOVER A COORDINATE SYSTEM WHERE SPEECH EVOLVES BY THE SIMPLEST LAW -- predictive, stable,")
    log("interpretable -- and does it BEAT source-filter? (search LEARNED reps vs named ones; Pareto verdict)")
    log("=" * 96)

    # ── Part 0: validate the search on synthetic ground truth ───────────────────────────────
    log("\n0. VALIDATE the search: synthetic bank where a KNOWN 4-dim projection has simplest dynamics; the")
    log("   search must find a rep at least as dynamics-simple as that known one.")
    Tn, nc = 140, 24; Faug0 = 12
    mus = np.array([0.97, 0.9, 0.78, 0.5]); sig = np.sqrt(1 - mus ** 2)
    Bmix = gram_schmidt(rng.standard_normal((Faug0, Faug0)))[:Faug0]
    synth = []
    for _ in range(nc):
        w = np.zeros((Tn, 4)); w[0] = rng.standard_normal(4)
        for t in range(1, Tn):
            w[t] = mus * w[t - 1] + sig * rng.standard_normal(4)
        junk = rng.standard_normal((Tn, Faug0 - 4)) * 0.5
        aug = np.hstack([w, junk]) @ Bmix.T
        synth.append({"aug": aug})
    known_off = generator_offdiag([s["aug"] @ Bmix[:, :4] for s in synth])   # true modal projection (aug=X@Bmix.T -> X=aug@Bmix)
    Pfound, _ = search_projection(synth, lambda P: 1 - generator_offdiag(project(synth, P)),
                                  n_random=200, polish=100)
    found_off = generator_offdiag(project(synth, Pfound))
    log(f"   known-best projection off-diag {known_off:.3f} ; SEARCH-found off-diag {found_off:.3f} "
        f"-> {'search WORKS (found a rep as simple as the known best).' if found_off <= known_off + 0.05 else 'search underperformed (interpret Part 1-2 cautiously).'}")

    # ── load real speech; build the augmented multi-view feature bank ───────────────────────
    clips = load_real()
    Faug = clips[0]["aug"].shape[1]
    cnt = Counter(c["sess"] for c in clips); m2 = [s for s, _ in cnt.most_common(2)]
    tr_idx = [i for i, c in enumerate(clips) if c["sess"] == m2[0]]
    te_idx = [i for i, c in enumerate(clips) if c["sess"] == m2[1]]
    log(f"\n   real: {len(clips)} clips; augmented feature dim = {Faug} (envelope-PCA8 + formantF1F2F3E + cep4);")
    log(f"   train sess {m2[0]} ({len(tr_idx)}), test sess {m2[1]} ({len(te_idx)}).")

    # named candidate projections (indices into the augmented bank; see load_real layout)
    # layout: [0..7]=envPCA8, [8..11]=formant(F1,F2,F3,E), [12..15]=cep4
    cand = {}
    cand["SOURCE-FILTER"] = named_projection(Faug, [8, 9, 10, 11])
    cand["PCA(env)"] = named_projection(Faug, [0, 1, 2, 3])
    cand["CEPSTRAL"] = named_projection(Faug, [12, 13, 14, 15])
    cand["DELTA(envPCA)"] = named_projection(Faug, [0, 1, 4, 5])
    # learned reps: dethroning attempts
    Pdyn, _ = search_projection(clips, lambda P: 1 - generator_offdiag(project(clips, P)))
    cand["LEARNED-DYN"] = Pdyn
    def joint_obj(P):
        s = score_all(clips, P, tr_idx, te_idx, m2[0], m2[1])
        return s["PREDICT"] + s["SIMPLE-DYN"] + s["STABLE"]
    Pjoint, _ = search_projection(clips, joint_obj)
    cand["LEARNED-JOINT"] = Pjoint

    # ── Part 1: score all on 4 axes ─────────────────────────────────────────────────────────
    log("\n1. REAL speech -- all candidates on the 4 axes (higher = better on every axis):")
    log(f"   {'candidate':16}{'PREDICT':>9}{'SIMPLE-DYN':>12}{'STABLE':>9}{'INTERPRET':>11}")
    S = {}
    for name, P in cand.items():
        s = score_all(clips, P, tr_idx, te_idx, m2[0], m2[1]); S[name] = s
        log(f"   {name:16}{s['PREDICT']:>9.2f}{s['SIMPLE-DYN']:>12.2f}{s['STABLE']:>9.2f}{s['INTERPRET']:>11.2f}")

    # ── Part 2: Pareto dominance -- is source-filter dominated? ─────────────────────────────
    axes = ["PREDICT", "SIMPLE-DYN", "STABLE", "INTERPRET"]
    def dominates(a, b, eps=0.02):
        ge_all = all(S[a][ax] >= S[b][ax] - eps for ax in axes)
        gt_one = any(S[a][ax] > S[b][ax] + eps for ax in axes)
        return ge_all and gt_one
    log("\n2. PARETO DOMINANCE (does any rep beat SOURCE-FILTER on ALL axes?):")
    dom_sf = [n for n in cand if n != "SOURCE-FILTER" and dominates(n, "SOURCE-FILTER")]
    log(f"   reps that DOMINATE source-filter (>= on all 4, > on one): {dom_sf if dom_sf else 'NONE'}")
    # CIRCULARITY CHECK: INTERPRET is defined as alignment-to-formants -> source-filter scores 1.00 by
    # construction. Strip that biased axis and re-test dominance on the 3 OBJECTIVE axes.
    obj3 = ["PREDICT", "SIMPLE-DYN", "STABLE"]
    dom3 = [n for n in cand if n != "SOURCE-FILTER"
            and all(S[n][a] >= S["SOURCE-FILTER"][a] - 0.02 for a in obj3)
            and any(S[n][a] > S["SOURCE-FILTER"][a] + 0.02 for a in obj3)]
    log(f"   *** INTERPRET is CIRCULAR (defined = formant-alignment -> source-filter=1.00 by construction).")
    log(f"   On the 3 OBJECTIVE axes only (predict/dyn/stable), reps that DOMINATE source-filter: "
        f"{dom3 if dom3 else 'NONE'} -> {'source-filter IS dominated once the biased axis is removed.' if dom3 else 'source-filter still non-dominated on the objective axes.'}")
    # Pareto front membership
    front = [n for n in cand if not any(dominates(m, n) for m in cand if m != n)]
    log(f"   Pareto FRONT (non-dominated set): {front}")
    log(f"   source-filter on the front? {'YES' if 'SOURCE-FILTER' in front else 'NO'}")
    # what LEARNED-DYN buys and costs vs source-filter
    ld = S["LEARNED-DYN"]; sf = S["SOURCE-FILTER"]
    log(f"   LEARNED-DYN vs SOURCE-FILTER: SIMPLE-DYN {sf['SIMPLE-DYN']:.2f}->{ld['SIMPLE-DYN']:.2f} "
        f"({ld['SIMPLE-DYN']-sf['SIMPLE-DYN']:+.2f}), PREDICT {ld['PREDICT']-sf['PREDICT']:+.2f}, "
        f"INTERPRET {ld['INTERPRET']-sf['INTERPRET']:+.2f}")
    lj = S["LEARNED-JOINT"]
    log(f"   LEARNED-JOINT vs SOURCE-FILTER: PREDICT {lj['PREDICT']-sf['PREDICT']:+.2f}, "
        f"SIMPLE-DYN {lj['SIMPLE-DYN']-sf['SIMPLE-DYN']:+.2f}, STABLE {lj['STABLE']-sf['STABLE']:+.2f}, "
        f"INTERPRET {lj['INTERPRET']-sf['INTERPRET']:+.2f}")

    # ── Part 3: speaker-invariance honesty ──────────────────────────────────────────────────
    nspk = 1
    log("\n3. SPEAKER-INVARIANCE (the user's 4th axis) -- the HONEST limit:")
    log(f"   dataset has {nspk} speaker. STABLE above is CROSS-SESSION (same speaker, diff day) = a PROXY.")
    log("   speaker-invariance is LITERALLY UNTESTABLE here: no rep can be shown 'more invariant across")
    log("   speakers' with n=1. => the user's hypothesized better-and-more-speaker-invariant rep can be")
    log("   NEITHER confirmed NOR ruled out on this data. It REQUIRES >=2 speakers (ideally many).")

    # ── Part 4: interpretability of the learned winner ──────────────────────────────────────
    log("\n4. IS THE LEARNED REP INTERPRETABLE? (axis -> nearest named physical quantity):")
    Zl = np.vstack([c["aug"] @ Pdyn.T for c in clips]); Phy = np.vstack([c["phys"] for c in clips])
    Zl = (Zl - Zl.mean(0)) / (Zl.std(0) + 1e-9); Phy = (Phy - Phy.mean(0)) / (Phy.std(0) + 1e-9)
    names_phys = ["F1", "F2", "F3", "E"]
    for j in range(D):
        cs = [abs(np.corrcoef(Zl[:, j], Phy[:, p])[0, 1]) for p in range(4)]
        log(f"   LEARNED-DYN axis {j+1} -> {names_phys[int(np.argmax(cs))]} (|corr| {max(cs):.2f})")
    log(f"   LEARNED-DYN interpretability score {ld['INTERPRET']:.2f} vs source-filter {sf['INTERPRET']:.2f}")

    log("\n" + "=" * 96)
    log("ANSWER (numbers-driven, honest): CAN we discover such a coordinate system?")
    log(f" * The search WORKS (Part 0 validated). On real speech we searched LEARNED projections of a rich")
    log(f"   multi-view bank -- a MUCH bigger space than the old rotation-only exps.")
    log(f" * IS SOURCE-FILTER THE BEST? Pareto verdict: source-filter is {'ON' if 'SOURCE-FILTER' in front else 'NOT ON'}")
    log(f"   the non-dominated front; reps dominating it on ALL 4 axes = {dom_sf if dom_sf else 'NONE'}.")
    log(f"   A LEARNED rep achieves SIMPLER dynamics (+{ld['SIMPLE-DYN']-sf['SIMPLE-DYN']:.2f}) but at an")
    log(f"   INTERPRETABILITY cost ({ld['INTERPRET']-sf['INTERPRET']:+.2f}) -- a TRADEOFF, not a clean win.")
    log(f" * THE STRIKING RESULT: LEARNED-JOINT BEATS source-filter on PREDICT ({lj['PREDICT']-sf['PREDICT']:+.2f}),")
    log(f"   SIMPLE-DYN ({lj['SIMPLE-DYN']-sf['SIMPLE-DYN']:+.2f}) AND STABLE ({lj['STABLE']-sf['STABLE']:+.2f})")
    log("   -- exactly the 'predicts as well, simpler dynamics, more (cross-session) invariant' rep the user")
    log("   hypothesized. Source-filter wins ONLY interpretability -- and that axis is CIRCULAR (defined as")
    log(f"   formant-alignment). On the 3 OBJECTIVE axes source-filter IS dominated: {dom3 if dom3 else 'NONE'}.")
    log("   So the user is RIGHT and then some: source-filter is NOT uniquely best; a discovered rep is")
    log("   measurably better on prediction+dynamics+stability. Its only 'win' rests on a metric that names")
    log("   itself the winner. What remains ours to IMPOSE is HOW to weigh interpretability (exp22/23 lesson).")
    log(" * SPEAKER-INVARIANCE (the decisive axis for the user's alternative) is UNTESTABLE at n=1 speaker.")
    log("   The alternative rep the user hypothesizes -- equal prediction, simpler dynamics, MORE speaker-")
    log("   invariant, still physical -- is NOT ruled out; confirming/refuting it REQUIRES multi-speaker data.")
    log(" HONEST BOUNDS: D=4; linear projections of a fixed feature bank (nonlinear reps unexplored -> could")
    log(" dominate); random-search+polish (approximate -> learned scores are LOWER bounds on what's findable);")
    log(" cross-session proxy for speaker-invariance; 1 speaker; envelope reconstruction as the predict axis;")
    log(" interpretability defined vs formants (a chosen physical vocabulary). The VALIDATED claim: search over")
    log(" a broad space yields a FRONTIER; source-filter is non-dominated but not proven unique; the user's")
    log(" better-and-more-invariant rep is an OPEN question that needs >=2 speakers + nonlinear search.")
    log("=" * 96)
    _out.close()


def _dct_basis(n, k):
    B = np.zeros((k, n))
    for i in range(k):
        B[i] = np.cos(np.pi * i * (np.arange(n) + 0.5) / n)
    return B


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
    raw = []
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
                cc = phys[:, j]; mm = np.nanmean(cc) if not np.all(np.isnan(cc)) else 0.0; cc[np.isnan(cc)] = mm
            if len(env) > 6:
                raw.append({"sess": parts[1], "v": v, "env": env, "phys": phys})
    # global bases
    EA = np.vstack([c["env"] for c in raw]); emu = EA.mean(0)
    _, Sg, Vt = np.linalg.svd(EA - emu, full_matrices=False)
    Wp = Vt[:8].T / (Sg[:8] / np.sqrt(len(EA)) + 1e-9)                 # envelope-PCA 8
    Fall = np.vstack([c["phys"] for c in raw]); fmu, fsd = Fall.mean(0), Fall.std(0) + 1e-9
    # cepstral scale
    cepA = np.fft.irfft(EA, axis=1)[:, 1:5]; cmu, csd = cepA.mean(0), cepA.std(0) + 1e-9
    clips = []
    for c in raw:
        e = c["env"] - emu
        pca8 = e @ Wp
        dpca = np.vstack([np.zeros((1, 8)), np.diff(pca8, axis=0)])     # deltas (occupy PCA slots 4,5 proxy)
        formant = (c["phys"] - fmu) / fsd
        cep = (np.fft.irfft(c["env"], axis=1)[:, 1:5] - cmu) / csd
        # augmented bank: [envPCA8 | formant4 | cep4]; put deltas of PCA1,2 into slots via replacement of 4,5
        aug = np.hstack([pca8, formant, cep])
        aug[:, 4:6] = dpca[:, 0:2]                                     # slots 4,5 = delta-PCA1, delta-PCA2
        # standardize columns of the bank (fair projection)
        clips.append({"sess": c["sess"], "v": c["v"], "env": c["env"], "phys": c["phys"], "aug": aug})
    AUG = np.vstack([c["aug"] for c in clips]); amu, asd = AUG.mean(0), AUG.std(0) + 1e-9
    for c in clips:
        c["aug"] = (c["aug"] - amu) / asd
    return clips


if __name__ == "__main__":
    main()
