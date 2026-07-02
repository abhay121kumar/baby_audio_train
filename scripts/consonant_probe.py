"""ISOLATED Consonant Probe (Phase 1) -- M N S F. SEPARATE code + log + DB from the locked vowel pipeline.

WHY isolated (user directive 2026-06-30): do NOT mix this phase with the vowel-phase code/data so analysis
can't get contaminated; cluster into the main pipeline later ONLY if the data justifies it.
  - DB:  baby_state.db.consonant-probe-v1   (NEVER touches baby_state.db / the locked vowel DB)
  - log: logs/consonant-probe-<ts>.log
  - templates store the FULL 26-dim feature (no C0 drop) so benchmark can compare 26-dim vs drop-C0-24-dim
    from ONE enrollment (Phase 2) -- the C0 toggle lives HERE, not in the shared matcher.

Reuses ONLY generic capture (enroll_letters._record/_analyze) + verified primitives
(MfccDtwMatcher._mfcc/_delta/_dtw). It imports NO vowel-phase recognition logic (train_letters / recognize /
eval_golden / core.domain.recognition).

SUCCESS CRITERIA (defined upfront, user 2026-06-30):
  PASS      accuracy >= 90%  -> the global recognizer generalizes (no architecture split needed)
  SOFT-FAIL 70-90%           -> close; needs config tweaks (threshold / onset weighting / segmentation)
  HARD-FAIL < 70%            -> architecture change (per-class recognizer) becomes justified

USAGE:  python scripts/consonant_probe.py            # ENROLL M N S F (writes probe DB)
        python scripts/consonant_probe.py --benchmark # measure: 26-dim vs drop-C0-24-dim + verdict + golden dump
"""
import datetime
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from enroll_letters import RECORD_SECONDS, SR, _Tee, _analyze, _record  # noqa: E402  (generic capture only)

LETTERS = ["m", "n", "s", "f"]
STYLES = ("normal", "low", "high", "quiet", "loud", "fast", "slow")
STYLE_HINT = {"normal": "NORMAL pitch", "low": "LOW pitch (deep voice)", "high": "HIGH pitch (squeaky)",
              "quiet": "QUIET (low volume)", "loud": "LOUD (high volume)", "fast": "FAST (say it quick)",
              "slow": "SLOW (drag it out)"}
PROBE_DB = str(ROOT / "baby_state.db.consonant-probe-v1")
GOLDEN_DIR = ROOT / "eval" / "consonant_probe_v1"
PASS_THR, SOFT_THR = 0.90, 0.70
FEAT_FULL = 26              # stored feature width (MFCC 13 + delta 13)
DROP = [0, 13]             # C0 + delta-C0 columns (the drop-C0 / 24-dim mode)


# ── pure, unit-testable logic ────────────────────────────────────────────────
def probe_verdict(accuracy: float) -> str:
    if accuracy >= PASS_THR:
        return "PASS (global recognizer generalizes -> no architecture split needed)"
    if accuracy >= SOFT_THR:
        return "SOFT-FAIL (close -> needs config tweaks: threshold / onset weighting / segmentation)"
    return "HARD-FAIL (architecture change / per-class recognizer becomes justified)"


def score(query, enrolled: dict, dtw, drop_c0: bool):
    """Rank letters by MIN DTW over their templates. drop_c0=True slices C0+dC0 (24-dim) from BOTH sides.
    `enrolled`: letter -> list of (frames,26) arrays. `dtw`: callable(a,b)->float. Returns [(letter,dist)] asc."""
    import numpy as np
    q = np.delete(query, DROP, axis=1) if drop_c0 else query
    scored = []
    for letter, tpls in enrolled.items():
        ds = [dtw(q, (np.delete(t, DROP, axis=1) if drop_c0 else t)) for t in tpls]
        if ds:
            scored.append((letter, min(ds)))
    scored.sort(key=lambda x: x[1])
    return scored


def confusion(trials):
    """trials: list of (truth, heard). Returns {truth: {heard: count}}."""
    m = {}
    for truth, heard in trials:
        m.setdefault(truth, {})
        m[truth][heard] = m[truth].get(heard, 0) + 1
    return m


def accuracy(trials):
    return (sum(1 for t, h in trials if t == h) / len(trials)) if trials else 0.0


def _norm(s):
    return (s or "").strip().lower()


def _ask_typed(prompt):
    try:
        return input(prompt).strip()
    except EOFError:
        return ""


# ── feature: FULL 26-dim (faithful to extract_features MINUS the C0 drop) ─────
def _feat26(seg, matcher):
    import numpy as np
    pcm = (np.clip(seg, -1.0, 1.0) * 32768.0).astype("int16").tobytes()   # same int16 round-trip as production
    sig = np.frombuffer(pcm, dtype="int16").astype("float32") / 32768.0
    peak = float(np.max(np.abs(sig))) if sig.size else 0.0
    if peak > 0:
        sig = sig / peak
    mfcc = matcher._mfcc(sig)
    return np.concatenate([mfcc, matcher._delta(mfcc)], axis=1).astype("float32")   # (frames, 26)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    import uuid

    import numpy as np
    from core.dto import AcousticTemplateDTO, TokenMasteryDTO
    from core.enums import FeatureType
    from infrastructure.acoustic import MfccDtwMatcher
    from infrastructure.clock import SystemClock
    from storage.connection import SqliteDatabase
    from storage.repositories import AcousticMemoryRepo, TokenMasteryRepo

    benchmark = "--benchmark" in sys.argv[1:]
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    fh = open(logs / f"consonant-probe-{ts}.log", "w", encoding="utf-8")
    sys.stdout = _Tee(sys.stdout, fh)
    clock = SystemClock()
    db = SqliteDatabase(PROBE_DB)
    conn = db.connection()
    tokens = TokenMasteryRepo(conn)
    acoustic = AcousticMemoryRepo(conn)
    matcher = MfccDtwMatcher(use_cmn=False)   # same CMN choice as vowels; C0 is toggled HERE, not in the matcher

    def capture(letter, style):
        while True:
            print(f"  {letter.upper()} - say it:  {STYLE_HINT[style]}")
            input(f'  > Press Enter, then say "{letter.upper()}"... ')
            print("  Recording... speak now!")
            audio, _raw = _record(RECORD_SECONDS)
            seg, peak, dur, reasons = _analyze(audio)
            if seg is not None:
                return seg, peak, dur
            print(f"    (didn't catch it: {'; '.join(reasons)} - let's try again)")

    def load_roles():
        enr = {}
        for (tok,) in conn.execute("SELECT DISTINCT token_id FROM acoustic_memory").fetchall():
            enr[tok] = [(t.role, np.frombuffer(t.vector_blob, dtype="float32").reshape(-1, FEAT_FULL))
                        for t in acoustic.list_for_token(tok)]
        return enr

    print("=========================================")
    print(" Nexa CONSONANT PROBE  (ISOLATED phase 1 -- M N S F)")
    print(f" DB: {pathlib.Path(PROBE_DB).name}   (separate; vowel DB untouched)")
    print("=========================================\n")

    if not benchmark:
        print("----- PHASE 1: capture each letter in all 7 styles -----\n")
        for letter in LETTERS:
            tok = letter
            if tokens.get(tok) is None:
                tokens.upsert(TokenMasteryDTO(tok, 0.0, 0, 0, 0.3, clock.now_ms()))
            conn.execute("DELETE FROM acoustic_memory WHERE token_id=?", (tok,))   # clean re-enroll
            conn.commit()
            print(f"--- Letter {letter.upper()} ---")
            for style in STYLES:
                seg, peak, dur = capture(letter, style)
                f = _feat26(seg, matcher)
                existing = load_roles()                     # preview against prior templates (drop-C0 24-dim)
                if existing:
                    sc = score(f, {l: [a for _, a in rs] for l, rs in existing.items()}, matcher._dtw, drop_c0=True)
                    print(f"  Nexa heard: {sc[0][0].upper()}")
                    print("  Top matches:")
                    for t, d in sc[:4]:
                        print(f"    {t.upper()} -> distance {d:.1f}")
                else:
                    print("  Nexa heard: (first sound -- nothing to compare yet)")
                    sc = None
                typed = _ask_typed("  > What did you actually say? type it: ")
                if sc is not None and typed:
                    ok = _norm(sc[0][0]) == _norm(typed)
                    print("  RESULT: MATCH" if ok else
                          f"  RESULT: MISMATCH  (Nexa heard {sc[0][0].upper()}, you said {typed!r})")
                acoustic.upsert_by_style(AcousticTemplateDTO(
                    f"{letter}:{style}", tok, FeatureType.MFCC, FEAT_FULL, f.tobytes(), peak, style, clock.now_ms()))
                conn.commit()
                print(f"    stored {letter.upper()} : {style}   (peak {peak:.3f}, {dur:.2f}s)\n")
            print()
        print("PHASE 1 done.  Next: run  scripts/run_consonant_probe.ps1 --benchmark")
        db.close()
        return

    # ---- BENCHMARK: per-line = drop-C0-24-dim (current config); 26-dim compared in the summary ----
    roles = load_roles()
    if not roles:
        print(" No probe templates -- run PHASE 1 (enroll) first.")
        db.close()
        return
    enrolled = {l: [a for _, a in rs] for l, rs in roles.items()}
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    print("----- BENCHMARK MODE  (fixed templates, no DB writes) -----\n")
    trials = {"26": [], "24": []}
    for letter in LETTERS:
        print(f"--- Letter {letter.upper()} ---")
        for style in STYLES:
            seg, peak, dur = capture(letter, style)
            q = _feat26(seg, matcher)
            np.save(GOLDEN_DIR / f"{letter}_{style}.npy", q)        # golden dump (features only; Rule 30)
            sc24 = score(q, enrolled, matcher._dtw, drop_c0=True)
            sc26 = score(q, enrolled, matcher._dtw, drop_c0=False)
            heard = sc24[0][0]
            trials["24"].append((letter, heard))
            trials["26"].append((letter, sc26[0][0]))
            qd = np.delete(q, DROP, axis=1)
            wr = min(roles[heard], key=lambda ra: matcher._dtw(qd, np.delete(ra[1], DROP, axis=1)))[0]
            top = " | ".join(f"{l.upper()} {d:.1f}" for l, d in sc24[:3])
            print(f"    {STYLE_HINT[style]:24} -> heard {heard.upper()} via {heard.upper()}:{wr}   ({top})   "
                  f"{'OK' if heard == letter else 'WRONG'}")
        print()

    print("=========================================")
    for mode in ("26", "24"):
        acc = accuracy(trials[mode])
        n = len(trials[mode])
        print(f" {('FULL 26-dim' if mode=='26' else 'drop-C0 24-dim')}: {int(acc*n)}/{n} = {acc*100:.1f}%   "
              f"-> {probe_verdict(acc)}")
    print("\n confusion (drop-C0 24-dim; row=truth, col=heard):")
    cm = confusion(trials["24"])
    cols = sorted({h for d in cm.values() for h in d})
    print("        " + " ".join(f"{c.upper():>4}" for c in cols))
    for truth in sorted(cm):
        print(f"   {truth.upper():>4}  " + " ".join(f"{cm[truth].get(c, 0):>4}" for c in cols))
    print("=========================================")
    print(f"(golden features dumped: {GOLDEN_DIR}\\)")
    db.close()


if __name__ == "__main__":
    main()
