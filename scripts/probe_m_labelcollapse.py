"""ISOLATED label-collapse test (GENERIC, token via --token; default 'm'). NOTE: filename kept for
continuity -- it now handles any token (m, n, ...); consolidate/rename during the 'cluster all' phase.
Question: does a single consonant label contain TWO acoustic sub-families (pure phoneme vs letter-name)?

FULLY ISOLATED from the locked production pipeline (CLAUDE.md Rule 11):
  - touches NOTHING production: no recognition.py, no global MFCC/DTW change, no production DB,
    no feature-version change. Reuses ONLY read-only primitives: enroll_letters._record/_analyze
    (capture) + MfccDtwMatcher._mfcc/_delta/_dtw.
  - own outputs: eval/<token>_labelcollapse_v1/*.npy ; log logs/<token>-labelcollapse-<ts>.log.
Design (fixed after the M run): INTERLEAVED capture (breaks block-order confound) + faint-reject
(neutral redo, Rule 10) + active DRIFT CONTROL (early-vs-late) + PRODUCTION STABILITY compare (F009).
ONE run: capture 16 -> clustering + between/within + LOO FORM accuracy + drift control + stability, 26d & 24d.

USAGE: python scripts/probe_m_labelcollapse.py [--token m|n|...]
"""
import datetime
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from enroll_letters import RECORD_SECONDS, SR, _Tee, _analyze, _record  # noqa: E402  (generic capture only)

N_PER = 8
DROP = [0, 13]
MIN_PEAK = 0.12          # reject faint captures (clean-data hygiene; neutral redo, never "speak louder" -> Rule 10)
FAINT_RETRIES = 5        # after this many faint tries, keep the loudest attempt (flagged), don't loop forever

# token -> (phoneme_form, name_form, phoneme_hint, name_hint)
TOKENS = {
    "m": ("mmm", "em", 'hum "mmm" -- lips CLOSED, NO vowel, steady',
          'say "EM" as ONE syllable (EH+M, like the alphabet) -- NOT "E" then "M"'),
    "n": ("nnn", "en", 'hum "nnn" -- tongue behind top teeth, NO vowel, steady',
          'say "EN" as ONE syllable (EH+N, like the alphabet) -- NOT "E" then "N"'),
    "s": ("sss", "ess", 'hiss "sss" -- steady, NO vowel',
          'say "ESS" as ONE syllable (EH+S, like the alphabet) -- NOT "E" then "S"'),
    "f": ("fff", "eff", 'blow "fff" -- steady, NO vowel',
          'say "EFF" as ONE syllable (EH+F, like the alphabet) -- NOT "E" then "F"'),
}


# ── pure, unit-testable logic (unchanged from the M run) ─────────────────────
def frame_avg(seq, drop):
    import numpy as np
    s = np.delete(seq, DROP, axis=1) if drop else seq
    return s.mean(axis=0)


def cluster2(vecs):
    import numpy as np
    V = np.stack(vecs)
    n = len(V)
    D = np.sqrt(((V[:, None] - V[None]) ** 2).sum(-1))
    i, j = np.unravel_index(np.argmax(D), D.shape)
    return [0 if D[k, i] <= D[k, j] else 1 for k in range(n)]


def purity(assign, labels):
    from collections import Counter
    n = len(labels)
    got = 0
    for cid in (0, 1):
        grp = [labels[k] for k in range(n) if assign[k] == cid]
        if grp:
            got += Counter(grp).most_common(1)[0][1]
    return got / n


def between_within(vecs, labels, a, b):
    import numpy as np
    V = np.stack(vecs)
    ca = V[[k for k in range(len(labels)) if labels[k] == a]]
    cb = V[[k for k in range(len(labels)) if labels[k] == b]]
    ma, mb = ca.mean(0), cb.mean(0)
    between = float(np.linalg.norm(ma - mb))
    within = float((np.linalg.norm(ca - ma, axis=1).mean() + np.linalg.norm(cb - mb, axis=1).mean()) / 2)
    return between, within


def loo_form(seqs, labels, dtw, drop):
    import numpy as np
    arrs = [np.delete(s, DROP, axis=1) if drop else s for s in seqs]
    correct = 0
    for i in range(len(arrs)):
        best, bj = 1e9, -1
        for j in range(len(arrs)):
            if i == j:
                continue
            d = dtw(arrs[i], arrs[j])
            if d < best:
                best, bj = d, j
        correct += (labels[bj] == labels[i])
    return correct / len(labels)


def verdict(loo, ratio, pur):
    if loo >= 0.85 and ratio >= 1.3 and pur >= 0.85:
        return "TWO SUB-CLUSTERS -> label-collapse CONFIRMED"
    if loo <= 0.65 and ratio < 1.0:
        return "ONE DIFFUSE CLUSTER -> NOT label-collapse"
    return "AMBIGUOUS (small n=8/form) -> report numbers, no firm conclusion"


def stability(records, form):
    """Production-stability summary for one form (F009): total redos, faint-kept count, peak min/max/range."""
    rs = [r for r in records if r["form"] == form]
    peaks = [r["peak"] for r in rs]
    return {"retries": sum(r["retries"] for r in rs), "faint": sum(1 for r in rs if r["faint"]),
            "pmin": min(peaks), "pmax": max(peaks), "prange": max(peaks) - min(peaks),
            "pmean": sum(peaks) / len(peaks)}


def _feat_seq(seg, matcher):
    import numpy as np
    pcm = (np.clip(seg, -1.0, 1.0) * 32768.0).astype("int16").tobytes()
    sig = np.frombuffer(pcm, dtype="int16").astype("float32") / 32768.0
    peak = float(np.max(np.abs(sig))) if sig.size else 0.0
    if peak > 0:
        sig = sig / peak
    mfcc = matcher._mfcc(sig)
    return np.concatenate([mfcc, matcher._delta(mfcc)], axis=1).astype("float32")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    import numpy as np
    from infrastructure.acoustic import MfccDtwMatcher

    args = sys.argv[1:]
    token = args[args.index("--token") + 1].lower() if "--token" in args else "m"
    if token not in TOKENS:
        print(f"unknown token {token!r}; known: {list(TOKENS)}")
        return
    ph, nm, ph_hint, nm_hint = TOKENS[token]
    HINTS = {ph: ph_hint, nm: nm_hint}
    exp_dir = ROOT / "eval" / f"{token}_labelcollapse_v1"

    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    fh = open(logs / f"{token}-labelcollapse-{ts}.log", "w", encoding="utf-8")
    sys.stdout = _Tee(sys.stdout, fh)
    matcher = MfccDtwMatcher(use_cmn=False)   # read-only primitive use; production matcher unchanged
    exp_dir.mkdir(parents=True, exist_ok=True)

    print("=========================================")
    print(f" {token.upper()} LABEL-COLLAPSE TEST  (ISOLATED -- production pipeline untouched)")
    print(f" {N_PER}x pure '{ph}'  +  {N_PER}x letter-name '{nm}'  (interleaved, normal steady volume)")
    print("=========================================\n")

    def capture_one(form, pos):
        best = None
        retries = 0
        for attempt in range(FAINT_RETRIES + 1):
            print(f"--- capture {pos}/{2*N_PER}:  {form.upper()} ---")
            print(f"  say it:  {HINTS[form]}")
            input('  > Press Enter, then say it (normal, steady volume)... ')
            print("  Recording... speak now!")
            audio, _raw = _record(RECORD_SECONDS)
            seg, peak, dur, reasons = _analyze(audio)
            if seg is None:
                print(f"    (didn't catch it: {'; '.join(reasons)} - redoing)")
                retries += 1
                continue
            f = _feat_seq(seg, matcher)
            if peak >= MIN_PEAK:
                print(f"    captured  (peak {peak:.3f}, {dur:.2f}s, frames {f.shape[0]})\n")
                return f, peak, False, retries
            if best is None or peak > best[1]:
                best = (f, peak)
            retries += 1
            if attempt < FAINT_RETRIES:
                print(f"    (faint, peak {peak:.3f} < {MIN_PEAK} - redoing this sample for clean data)")
                continue
            print(f"    [kept best faint attempt, peak {best[1]:.3f}]\n")
            return best[0], best[1], True, retries

    schedule = []
    for _ in range(N_PER):
        schedule += [ph, nm]      # interleaved -> breaks the block-order confound
    records = []
    for pos, form in enumerate(schedule, 1):
        f, peak, faint, retries = capture_one(form, pos)
        idx = sum(1 for r in records if r["form"] == form) + 1
        np.save(exp_dir / f"{form}_{idx:02d}.npy", f)
        records.append({"pos": pos, "form": form, "seq": f, "peak": peak, "faint": faint, "retries": retries})

    ph_r = [r for r in records if r["form"] == ph]
    nm_r = [r for r in records if r["form"] == nm]
    seqs = [r["seq"] for r in ph_r] + [r["seq"] for r in nm_r]
    labels = [ph] * len(ph_r) + [nm] * len(nm_r)
    order_sorted = sorted(records, key=lambda r: r["pos"])
    half = len(records) // 2
    time_seqs = [r["seq"] for r in order_sorted]
    time_labels = ["early"] * half + ["late"] * (len(records) - half)

    print("=========================================")
    print(" CAPTURE ORDER (interleaved -- confound is now auditable):")
    print("  " + "  ".join(f"{r['pos']}:{r['form']}({r['peak']:.2f}{'F' if r['faint'] else ''})" for r in order_sorted))

    # --- PRODUCTION STABILITY compare (F009 generalization test) ---
    sp, sn = stability(records, ph), stability(records, nm)
    print("\n PRODUCTION STABILITY (F009 -- does pure-phoneme instability generalize?):")
    print(f"   {ph:>4} (phoneme):  redos {sp['retries']}  faint-kept {sp['faint']}  peak {sp['pmin']:.2f}-{sp['pmax']:.2f} (range {sp['prange']:.2f}, mean {sp['pmean']:.2f})")
    print(f"   {nm:>4} (name)   :  redos {sn['retries']}  faint-kept {sn['faint']}  peak {sn['pmin']:.2f}-{sn['pmax']:.2f} (range {sn['prange']:.2f}, mean {sn['pmean']:.2f})")
    holds = (sp["retries"] > sn["retries"]) and (sp["prange"] > sn["prange"])
    print(f"   -> F009 pattern (phoneme LESS stable than name) {'HOLDS for ' + token.upper() if holds else 'does NOT clearly hold for ' + token.upper()}")

    print("\n RESULTS")
    for drop, tag in ((False, "FULL 26-dim"), (True, "drop-C0 24-dim")):
        vecs = [frame_avg(s, drop) for s in seqs]
        pur = purity(cluster2(vecs), labels)
        btw, wth = between_within(vecs, labels, ph, nm)
        ratio = btw / max(wth, 1e-6)
        loo = loo_form(seqs, labels, matcher._dtw, drop)
        tvecs = [frame_avg(s, drop) for s in time_seqs]
        tb, tw = between_within(tvecs, time_labels, "early", "late")
        tratio = tb / max(tw, 1e-6)
        print(f"\n  [{tag}]")
        print(f"   (1) clustering purity vs {ph}/{nm} = {pur:.2f}   (loudness-sensitive -> low trust)")
        print(f"   (2) FORM between/within = {btw:.1f}/{wth:.1f} -> ratio {ratio:.2f}")
        print(f"   (3) leave-one-out FORM accuracy = {loo*100:.0f}%")
        print(f"   (4) DRIFT CONTROL early-vs-late ratio = {tratio:.2f}   (want ~1.0; near the FORM ratio => order/drift confound remains)")
        if ratio > 1.3 and loo >= 0.85 and tratio < ratio * 0.7:
            v = "LABEL-COLLAPSE SUPPORTED (form separates AND drift control is weak)"
        elif tratio >= ratio * 0.7:
            v = "INCONCLUSIVE -- drift/order confound still strong (early-vs-late separates too)"
        else:
            v = verdict(loo, ratio, pur)
        print(f"   (5) verdict: {v}")
    print("=========================================")
    print(f"Done.  (features in eval/{token}_labelcollapse_v1/ ; production untouched)")


if __name__ == "__main__":
    main()
