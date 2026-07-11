r"""Nexa training & lock harness (Path B) — build per-style templates, then lock each letter.

Default letters = the vowels a e i o u (one coherent family to start).

PHASE 1 - CAPTURE: say each letter in 7 styles (pitch: normal/low/high, volume: quiet/loud,
  speed: fast/slow). Each style is stored as EXACTLY ONE template (upsert_by_style) -> reference set.
PHASE 2 - LOCK: with all templates present, say each letter's 7 styles again; recognize each FRESH
  clip against the FULL set via the shared producer (auto-judge: heard == the letter we asked for).
  A wrong style is stored as a new example for that style (overwrites its slot) and re-tried, up to
  MAX_RETRIES (the learning loop). A letter LOCKS when >= MIN_PASS / 7 styles are heard correctly.

Shares the producer (core.domain.recognition) + capture (enroll_letters._record/_analyze/_Tee).
Single-threaded standalone (no session threads). Own log logs/train-<ts>.log. Stores at the matcher's
current _FEATURE_VERSION (no math change in Path B), so new templates coexist with existing ones.
"""
from __future__ import annotations

import datetime
import pathlib
import sys
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from enroll_letters import RECORD_SECONDS, SR, _Tee, _analyze, _record  # noqa: E402

from core.domain.recognition import recognize  # noqa: E402 -- shared PRODUCER (Rule 8)
from recognize_letters import _ask_typed, _norm  # noqa: E402 -- the decided ask + compare

DB_PATH = str(ROOT / "baby_state.db")
DEFAULT_LETTERS = ["a", "e", "i", "o", "u"]
STYLES = ["normal", "low", "high", "quiet", "loud", "fast", "slow"]
STYLE_HINT = {
    "normal": "NORMAL pitch",
    "low": "LOW pitch (deep voice)",
    "high": "HIGH pitch (squeaky)",
    "quiet": "QUIET (low volume)",
    "loud": "LOUD (high volume)",
    "fast": "FAST (say it quick)",
    "slow": "SLOW (drag it out)",
}
MIN_PASS = 6          # lock when >= 6 of 7 styles recognized correctly
MAX_RETRIES = 2       # per failing style: re-say + store-as-example this many times before moving on
FAINT_PEAK_WATCH = 0.05   # F004 recurrence-watch flag (matches doc/failures/F004): a capture below this raw
#                           peak is a PROVISIONAL faint-flag for the 1b low-SNR work -- REPORT-ONLY, NOT a
#                           gate. The real reject-reprompt threshold is to be DERIVED from the logged
#                           capture-peak distribution across live benchmark runs, not hardcoded here.


def evaluate_lock(passed: set, styles=STYLES, min_pass: int = MIN_PASS) -> bool:
    """Pure, testable lock rule: >= min_pass of the styles were recognized correctly."""
    return len(set(passed) & set(styles)) >= min_pass


def verify_style(letter, style, *, capture, feats, load_all, matcher, store,
                 recognize_fn=recognize, max_retries=MAX_RETRIES, emit=print,
                 ask_typed=None, roles_fn=None) -> bool:
    """Verify ONE style against the full template set; store ONLY the validated (passing) sample.

    S1 fix: a FAILED sample is NEVER persisted. The old loop stored the failed blob *before* the
    retry, overwriting the style's single template slot with a corrupted sample (proven: it left
    E:quiet as an I-nearest, E=36 outlier). Now we learn only from confirmed truth. Returns True
    iff the style was recognized correctly. Collaborators are injected so this is unit-testable.

    Rule 15 (2026-07-04): renders the BENCHMARK per-trial format — blind typed-ask FIRST (slip ->
    re-prompt, not counted), then the one-line reveal incl. the winning template role (via X:role).
    ask_typed/roles_fn are optional so pure-logic tests stay valid; production passes both.
    """
    tries = 0
    while True:
        seg, peak, dur = capture(letter, style)
        blob = feats(seg, dur)
        result = recognize_fn(blob, load_all(), matcher)
        if ask_typed is not None:
            typed = ask_typed("  > What did you actually say? type it: ")
            if _norm(typed) != _norm(letter):
                emit(f"    (you said {typed!r}, not {letter.upper()} - slip; re-prompting, not counted)\n")
                continue
        heard = (result.best_token or "?").upper()
        ok = bool(result.accepted and result.best_token == letter)
        winner_role = None                              # benchmark parity: report WHICH template won
        if roles_fn is not None and result.best_token and matcher is not None:
            roles = roles_fn().get(result.best_token, [])
            if roles:
                winner_role = min(roles, key=lambda rb: matcher.distance(blob, rb[1]))[0]
        via = f" via {heard}:{winner_role}" if winner_role else ""
        top = " | ".join(f"{t.upper()} {d:.1f}" for t, d in result.scores[:3])
        emit(f"    {STYLE_HINT[style]:24} -> heard {heard}{via}   ({top})   {'OK' if ok else 'WRONG'}")
        if ok:
            margin = (result.scores[1][1] - result.scores[0][1]) if len(result.scores) > 1 else float("inf")
            emit(f"    [store-quality] distance={result.best_distance:.1f} margin={margin:.1f}  (logged; no gate)")
            store(letter, style, blob, peak)            # store the VALIDATED sample (success only)
            return True
        tries += 1
        if tries > max_retries:
            emit(f"    {style} still off after {max_retries} tries - moving on (nothing stored)\n")
            return False
        emit(f"    heard {heard}, not {letter.upper()} - say {style} again "
             f"({tries}/{max_retries})  [not stored]\n")


def _percentiles(xs, ndigits=1) -> dict:
    """Pure: n/min/p25/median/p75/max of a list (linear-interpolated). ndigits controls rounding
    (default 1 for margins/distances; use ~4 for capture peaks, which live in the 0.01-1.0 range)."""
    if not xs:
        return {"n": 0}
    s = sorted(xs)
    n = len(s)

    def q(p):
        i = p / 100 * (n - 1)
        lo = int(i)
        hi = min(lo + 1, n - 1)
        f = i - lo
        return round(s[lo] * (1 - f) + s[hi] * f, ndigits)

    return {"n": n, "min": round(s[0], ndigits), "p25": q(25), "median": q(50), "p75": q(75), "max": round(s[-1], ndigits)}


def benchmark_metrics(trials: list) -> dict:
    """Pure: aggregate trials [{prompt,heard,correct,margin}] -> accuracy + margin pctiles + confusion."""
    n = len(trials)
    correct = sum(1 for t in trials if t["correct"])
    confusion: dict = {}
    for t in trials:
        confusion.setdefault(t["prompt"], {})
        confusion[t["prompt"]][t["heard"]] = confusion[t["prompt"]].get(t["heard"], 0) + 1
    correct_trials = [t for t in trials if t["correct"]]
    fragile = {                                       # REPORT-ONLY robustness counters (no gating)
        "margin_lt1": sum(1 for t in correct_trials if t["margin"] < 1.0),
        "margin_lt2": sum(1 for t in correct_trials if t["margin"] < 2.0),
        "distance_gt25": sum(1 for t in correct_trials if t.get("distance", 0) > 25.0),
    }
    exposure: dict = {}                               # per-template wins -> false-rate + risk (RANK only)
    for t in trials:
        wr = t.get("winner_role")
        if not wr:
            continue
        e = exposure.setdefault(f"{t['heard']}:{wr}", {"correct": 0, "wrong": 0, "_wm": []})
        if t["correct"]:
            e["correct"] += 1
        else:
            e["wrong"] += 1
            if t["margin"] != float("inf"):
                e["_wm"].append(t["margin"])
    for e in exposure.values():
        tot = e["correct"] + e["wrong"]
        wm = e.pop("_wm")
        e["false_rate"] = round(e["wrong"] / tot, 2) if tot else 0.0
        e["avg_wrong_margin"] = round(sum(wm) / len(wm), 1) if wm else 0.0
        e["risk"] = round(e["false_rate"] * e["avg_wrong_margin"], 1)   # confident-wrong ranks above coin-flip; RANK only, NOT a gate
    return {
        "n": n, "correct": correct,
        "accuracy": round(correct / n, 3) if n else 0.0,
        "margins": _percentiles([t["margin"] for t in trials if t["margin"] != float("inf")]),
        # capture-peak distribution (Rule-30-safe physical scalar) -> DEFINE the F004 faint threshold from
        # real data, not style labels (r8_u_normal was 'normal' style but peak 0.020). Report-only, NOT gated.
        "peaks": _percentiles([t["peak"] for t in trials if t.get("peak") is not None], ndigits=4),
        "faint": sum(1 for t in trials if t.get("peak") is not None and t["peak"] < FAINT_PEAK_WATCH),
        "confusion": confusion,
        "fragile": fragile,
        "exposure": exposure,
    }


def wrong_trial_diagnosis(blob, enrolled_roles, matcher, prompted, heard) -> dict:
    """Pure: for a WRONG trial, build the full per-template distance table + per-class mean distance +
    a front-end-vs-matcher verdict. If the HEARD class is closer ON AVERAGE -> the front-end already
    produced wrong-class features (DSP issue). If the PROMPTED class is closer on average but a single
    outlier template won (min-scoring) -> MATCHER issue. Settles Q5 per failure. (distance injected.)"""
    table, by_token = [], {}
    for tok, roles in enrolled_roles.items():
        for role, b in roles:
            d = matcher.distance(blob, b)
            table.append((f"{tok.upper()}:{role}", round(d, 1)))
            by_token.setdefault(tok.upper(), []).append(d)
    table.sort(key=lambda x: x[1])
    means = {t: round(sum(ds) / len(ds), 1) for t, ds in by_token.items()}
    p_mean = means.get(prompted.upper(), float("inf"))
    h_mean = means.get(heard.upper(), float("inf"))
    verdict = ("FRONT-END (heard class closer on average -> features already collapsed to wrong class)"
               if h_mean <= p_mean else
               "MATCHER (prompted class closer on average -> one outlier template stole it via min-scoring)")
    return {"table": table, "means": means, "prompted_mean": p_mean, "heard_mean": h_mean, "verdict": verdict}


def _dump_wrong_trial(debug_dir, prompt, style, heard, seg, blob, dur, enrolled_roles, matcher) -> None:
    """Side-effect: write a 4-stage debug dump for ONE wrong trial. Stores STATS + MFCC FEATURES only
    (never raw audio -> Rule 30); all on E: (Rule 1). This debugs OUR pipeline (Rule 10), not the user."""
    import numpy as np

    from infrastructure.acoustic import _FEAT_DIM
    diag = wrong_trial_diagnosis(blob, enrolled_roles, matcher, prompt, heard)
    s = np.asarray(seg, dtype="float64")
    rms = float(np.sqrt(np.mean(s * s))) if s.size else 0.0
    peak = float(np.max(np.abs(s))) if s.size else 0.0
    zcr = float(np.mean(np.abs(np.diff(np.sign(s))) > 0)) if s.size > 1 else 0.0
    mfdir = debug_dir / "wrong-mfcc"
    mfdir.mkdir(parents=True, exist_ok=True)
    mf = np.frombuffer(blob, dtype="float32").reshape(-1, _FEAT_DIM)
    np.save(mfdir / f"{prompt}_{style}.npy", mf)
    with open(debug_dir / "wrong-dumps.log", "a", encoding="utf-8") as f:
        f.write(f"=== WRONG: prompt={prompt.upper()} style={style} heard={heard} ===\n")
        f.write(f"  [stage1/2 trimmed-seg] rms={rms:.4f} peak={peak:.4f} dur={dur:.2f}s zcr={zcr:.3f}"
                f"   (raw audio NOT stored, Rule 30)\n")
        f.write(f"  [stage3 mfcc] -> wrong-mfcc/{prompt}_{style}.npy  (frames={mf.shape[0]}, dim={mf.shape[1]})\n")
        f.write("  [stage4 full distance table, sorted]:\n")
        for name, d in diag["table"]:
            f.write(f"      {name:10} {d}\n")
        f.write(f"  class means: {diag['means']}\n")
        f.write(f"  dist-to-prompted({prompt.upper()})={diag['prompted_mean']}  "
                f"dist-to-heard({heard})={diag['heard_mean']}\n")
        f.write(f"  >>> VERDICT: {diag['verdict']}\n\n")


def _dump_query_mfcc(dump_all_dir, letter, style, blob, heard, correct, distance, peak) -> None:
    """Side-effect: save EVERY benchmark query's MFCC (features only -> Rule 30; on E: -> Rule 1) so the
    FULL 35-query set can be offline re-scored under different aggregators (min vs mean-3). One .npy per
    (letter, style) + an index line. Used only with the --dump-all debug flag (Step-1 scorer validation).
    Index columns: token, style, heard, correct, distance, PEAK. Peak (raw-audio max-abs, a Rule-30-safe
    scalar) is appended so the F004 faint threshold can be derived from physical level, not style labels."""
    import numpy as np

    from infrastructure.acoustic import _FEAT_DIM
    mdir = dump_all_dir / "all-mfcc"
    mdir.mkdir(parents=True, exist_ok=True)
    mf = np.frombuffer(blob, dtype="float32").reshape(-1, _FEAT_DIM)
    np.save(mdir / f"{letter}_{style}.npy", mf)
    with open(dump_all_dir / "all-queries.log", "a", encoding="utf-8") as f:
        f.write(f"{letter}\t{style}\t{heard}\t{int(correct)}\t{distance:.2f}\t{peak:.4f}\n")


def benchmark_trial(letter, style, *, capture, feats, enrolled, matcher, ask_typed,
                    enrolled_roles=None, debug_dir=None, dump_all_dir=None, on_confirm=None,
                    recognize_fn=recognize, emit=print) -> dict:
    """One BENCHMARK trial against the FIXED template set. Re-prompts on a SLIP (typed != prompted)
    or a VAD failure (handled inside capture); NO recognition retry, NO DB write. Returns the scored
    trial {prompt,style,heard,correct,margin}. Collaborators injected so this is unit-testable.

    on_confirm(letter, style) fires exactly ONCE, only on a typed-confirmed (non-slip) capture -- the
    hook the --save-raw V2 dataset sink uses so raw audio is saved for confirmed samples only.
    """
    while True:
        seg, peak, dur = capture(letter, style)
        blob = feats(seg, dur)
        result = recognize_fn(blob, enrolled, matcher)
        typed = ask_typed("  > What did you actually say? type it: ")
        if _norm(typed) != _norm(letter):
            emit(f"    (you said {typed!r}, not {letter.upper()} - slip; re-prompting, not counted)\n")
            continue
        if on_confirm is not None:
            on_confirm(letter, style)                       # confirmed sample -> V2 raw sink (if enabled)
        heard = (result.best_token or "?").upper()
        correct = bool(result.accepted and result.best_token == letter)
        margin = round(result.scores[1][1] - result.scores[0][1], 1) if len(result.scores) > 1 else float("inf")
        winner_role = None                                  # WHICH template (role) of the heard token won
        if enrolled_roles and result.best_token and matcher is not None:
            roles = enrolled_roles.get(result.best_token, [])
            if roles:
                winner_role = min(roles, key=lambda rb: matcher.distance(blob, rb[1]))[0]
        via = f" via {heard}:{winner_role}" if winner_role else ""
        top = " | ".join(f"{t.upper()} {d:.1f}" for t, d in result.scores[:3])
        emit(f"    {STYLE_HINT[style]:24} -> heard {heard}{via}   ({top})   {'OK' if correct else 'WRONG'}")
        if not correct and debug_dir is not None and enrolled_roles and matcher is not None:
            _dump_wrong_trial(debug_dir, letter, style, heard, seg, blob, dur, enrolled_roles, matcher)
        if dump_all_dir is not None:
            _dump_query_mfcc(dump_all_dir, letter, style, blob, heard, correct, round(result.best_distance, 1), peak)
        return {"prompt": letter.upper(), "style": style, "heard": heard, "correct": correct,
                "margin": margin, "distance": round(result.best_distance, 1), "winner_role": winner_role,
                "peak": round(peak, 4)}


def benchmark_report(trials: list, emit=print) -> dict:
    """Print first-pass accuracy + margin distribution + confusion matrix; returns the metrics dict."""
    m = benchmark_metrics(trials)
    emit("=========================================")
    emit(f" BENCHMARK  first-pass accuracy = {m['correct']}/{m['n']} = {m['accuracy'] * 100:.1f}%")
    mg = m["margins"]
    if mg.get("n"):
        emit(f" margin distribution: min={mg['min']} p25={mg['p25']} median={mg['median']} p75={mg['p75']} max={mg['max']}")
    pk = m["peaks"]
    if pk.get("n"):
        emit(f" capture-peak distribution: min={pk['min']} p25={pk['p25']} median={pk['median']} p75={pk['p75']} max={pk['max']}")
        emit(f" faint captures (peak < {FAINT_PEAK_WATCH}, PROVISIONAL F004 watch, NOT gated): {m['faint']}/{pk['n']}")
    fr = m["fragile"]
    emit(f" fragile corrects (report-only, NOT gated): margin<1={fr['margin_lt1']}  "
         f"margin<2={fr['margin_lt2']}  distance>25={fr['distance_gt25']}")
    emit(" confusion (row = prompted, col = heard):")
    rows = sorted(m["confusion"])
    cols = sorted({h for c in m["confusion"].values() for h in c})
    emit("          " + " ".join(f"{h:>5}" for h in cols))
    for r in rows:
        emit(f"   {r:>5}   " + " ".join(f"{m['confusion'][r].get(h, 0):>5}" for h in cols))
    danger = {k: v for k, v in m["exposure"].items() if v["wrong"] > 0}
    if danger:
        emit(" template exposure (caused >=1 wrong; risk = false-rate x avg-wrong-margin; RANK ONLY, no gate):")
        for k, v in sorted(danger.items(), key=lambda kv: -kv[1]["risk"]):
            emit(f"   {k:10} correct={v['correct']}  wrong={v['wrong']}  false-rate={int(v['false_rate'] * 100)}%"
                 f"  avg-wrong-margin={v['avg_wrong_margin']}  risk={v['risk']}")
    emit("=========================================")
    return m


def run_benchmark(letters, *, capture, feats, enrolled, matcher, ask_typed,
                  enrolled_roles=None, debug_dir=None, dump_all_dir=None, on_confirm=None, emit=print) -> list:
    """BENCHMARK mode loop: fixed templates, no writes, no recognition retries; slips detected via typed.
    Wrong trials are dumped (features only) to debug_dir for root-cause analysis (Rule 10/30).
    With dump_all_dir set (--dump-all), EVERY query's MFCC is dumped for full-set offline re-scoring.
    With on_confirm set (--save-raw), each confirmed capture's raw audio is saved to the V2 dataset."""
    emit("----- BENCHMARK MODE  (fixed templates, no DB writes, no recognition retries) -----")
    emit(f" Enrolled: {' '.join(sorted(k.upper() for k in enrolled))}\n")
    trials = []
    for letter in letters:
        emit(f"--- Letter {letter.upper()} ---")
        for style in STYLES:
            trials.append(benchmark_trial(letter, style, capture=capture, feats=feats,
                                          enrolled=enrolled, matcher=matcher, ask_typed=ask_typed,
                                          enrolled_roles=enrolled_roles, debug_dir=debug_dir,
                                          dump_all_dir=dump_all_dir, on_confirm=on_confirm, emit=emit))
        emit("")
    benchmark_report(trials, emit=emit)
    return trials


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    from core.dto import AcousticTemplateDTO, TokenMasteryDTO, UtteranceDTO
    from core.enums import FeatureType
    from infrastructure.acoustic import MfccDtwMatcher, _FEATURE_VERSION
    from infrastructure.clock import SystemClock
    from storage.connection import SqliteDatabase
    from storage.repositories import AcousticMemoryRepo, TokenMasteryRepo

    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    args = sys.argv[1:]
    db_path = DB_PATH                              # default = frozen baby_state.db (unchanged behavior)
    if "--db" in args:                            # `--db PATH` -> target a staging/living DB (A->Z phases)
        i = args.index("--db")
        db_path = args[i + 1]
        args = args[:i] + args[i + 2:]            # drop --db + its value so PATH isn't parsed as a letter
    if "--styles" in args:                        # `--styles a,b,c` -> train/benchmark a SUBSET (e.g. skip clipped LOUD)
        i = args.index("--styles")
        globals()["STYLES"] = tuple(s.strip() for s in args[i + 1].split(",") if s.strip())
        args = args[:i] + args[i + 2:]            # drop --styles + value so it isn't parsed as a letter
    save_raw_dir = None                           # `--save-raw DIR` (benchmark only) -> also save each CONFIRMED raw
    if "--save-raw" in args:                       #   window to an isolated V2 dataset dir (Rule-30 exception, E: only).
        i = args.index("--save-raw")               #   This is how V2 raw capture reuses the BENCHMARK format -- NO new
        save_raw_dir = pathlib.Path(args[i + 1])   #   capture script/format (the repeated-mistake fix). See Rule 15.
        if not save_raw_dir.is_absolute():
            save_raw_dir = ROOT / args[i + 1]
        args = args[:i] + args[i + 2:]
    raw_pending: dict = {}                          # (letter,style) -> raw audio window, committed on typed-confirm
    benchmark = "--benchmark" in args
    dump_all = "--dump-all" in args                # Step-1: dump ALL 35 query MFCCs for full-set re-score
    letters = [a.lower() for a in args if not a.startswith("--")] or DEFAULT_LETTERS
    if save_raw_dir is not None and not benchmark:
        print(" NOTE: --save-raw only applies in --benchmark mode (the canonical capture format); ignoring.")
        save_raw_dir = None
    if not benchmark and pathlib.Path(db_path).resolve() == (ROOT / "baby_state.db").resolve():
        print(" REFUSED: training would WRITE to the FROZEN baby_state.db (Rule 13). Pass --db <other.db>.")
        return

    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    fh = open(logs / f"{'benchmark' if benchmark else 'train'}-{ts}.log", "w", encoding="utf-8")
    sys.stdout = _Tee(sys.stdout, fh)
    clock = SystemClock()
    db = SqliteDatabase(db_path)
    conn = db.connection()
    tokens = TokenMasteryRepo(conn)
    acoustic = AcousticMemoryRepo(conn)
    matcher = MfccDtwMatcher(use_cmn=False)  # sustained-vowel stage only; words/sentences keep CMN (default ON)

    def feats(seg, dur):
        pcm = (seg * 32768.0).astype("int16").tobytes()
        return matcher.extract_features(
            UtteranceDTO(uuid.uuid4().hex, pcm, SR, 0, int(dur * 1000), int(dur * 1000)))

    def store(letter, style, blob, quality):
        if tokens.get(letter) is None:
            tokens.upsert(TokenMasteryDTO(letter, 0.0, 0, 0, 0.3, clock.now_ms()))
        acoustic.upsert_by_style(AcousticTemplateDTO(
            f"{letter}:{style}", letter, FeatureType.MFCC, _FEATURE_VERSION,
            blob, quality, style, clock.now_ms()))
        conn.commit()

    def capture(letter, style):
        """Prompt + record one styled utterance; returns (seg, peak, dur) or re-prompts if too quiet."""
        while True:
            print(f"  {letter.upper()} - say it:  {STYLE_HINT[style]}")
            input(f'  > Press Enter, then say "{letter.upper()}"... ')
            print("  Recording... speak now!")
            audio, raw_peak = _record(RECORD_SECONDS)
            seg, peak, dur, reasons = _analyze(audio)
            if seg is not None:
                if save_raw_dir is not None:
                    raw_pending[(letter, style)] = audio   # stash; committed by on_confirm after typed-confirm
                return seg, peak, dur
            print(f"    (didn't catch it: {'; '.join(reasons)} - let's try again)")

    def on_confirm(letter, style):
        """--save-raw sink: after a typed-confirmed benchmark capture, save the RAW window to the V2
        dataset (Rule-30 exception, isolated dir, E: only). Filename encodes letter/session-ts/style ->
        unique across sessions (F008 anti-leakage), no manifest needed. No-op unless --save-raw is set."""
        if save_raw_dir is None:
            return
        audio = raw_pending.get((letter, style))
        if audio is None:
            return
        import numpy as np
        d = save_raw_dir / letter.lower()
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / f"{letter.lower()}_{ts}_{style}.npy", np.asarray(audio, dtype="float32"))

    def load_all():
        enr = {}
        for (tok,) in conn.execute("SELECT DISTINCT token_id FROM acoustic_memory").fetchall():
            enr[tok] = [t.vector_blob for t in acoustic.list_for_token(tok)]
        return enr

    if benchmark:
        print("=========================================")
        print(" Nexa BENCHMARK  (honest measurement -- NOTHING is written to the DB)")
        print(f" Letters: {' '.join(a.upper() for a in letters)}")
        print("=========================================\n")
        if save_raw_dir is not None:
            print(" >>> CORPUS CAPTURE MODE (--save-raw): you are RECORDING, not being graded.")
            print(" >>> Nexa only knows the TRAINED letters; for any UNTRAINED letter every line")
            print(" >>> below will read WRONG and the final accuracy is MEANINGLESS. That is EXPECTED.")
            print(" >>> The point of this run is the SAVED CLIPS. Ignore 'heard X / WRONG / accuracy'.\n")
        enrolled = load_all()
        if not enrolled:
            print(" No templates found - run training first.")
            db.close()
            return
        enrolled_roles = {tok: [(t.role, t.vector_blob) for t in acoustic.list_for_token(tok)]
                          for tok in enrolled}                 # role-tagged, for winner-template stats
        debug_dir = logs / f"debug-{ts}"                       # wrong-trial feature dumps land here (Rule 30: features only)
        all_dir = debug_dir if dump_all else None              # --dump-all: ALL 35 query MFCCs (full-set re-score)
        run_benchmark(letters, capture=capture, feats=feats, enrolled=enrolled,
                      matcher=matcher, ask_typed=_ask_typed, enrolled_roles=enrolled_roles,
                      debug_dir=debug_dir, dump_all_dir=all_dir,
                      on_confirm=on_confirm if save_raw_dir is not None else None)
        print(f"(wrong-trial debug dumps, if any: {debug_dir}\\wrong-dumps.log)")
        if dump_all:
            print(f"(all-35 query MFCCs dumped for offline re-score: {debug_dir}\\all-mfcc\\)")
        if save_raw_dir is not None:
            print(f"(V2 raw windows saved to: {save_raw_dir}  -- confirmed captures only, Rule-30 exception)")
            print(" >>> CAPTURE DONE. The accuracy/confusion above is MEANINGLESS for untrained letters")
            print(" >>> (Nexa only knows the trained set). Success here = the clips saved, nothing else.")
        db.close()
        return

    print("=========================================")
    print(" Nexa training & lock")
    print(f" Letters: {' '.join(a.upper() for a in letters)}")
    print(" Each letter is said 7 ways: pitch normal/low/high, volume quiet/loud, speed fast/slow.")
    print("=========================================\n")

    # ---- PHASE 1: capture per-style templates ----
    # Rule 15 (2026-07-04): the per-trial screen IS benchmark_trial — the ONE canonical format
    # (blind "type it" FIRST, then "-> heard X via X:role (top3) OK/WRONG"). The old reveal-first
    # "Nexa heard:/Top matches:/RESULT:" training screen is DELETED. Training's only additions:
    # the "stored" write-confirmation line + Phase-2 lock summary.
    print("----- PHASE 1: capture each letter in all 7 styles -----\n")
    last = {}                                          # confirmed capture stash (blob/peak/dur) for store

    def capture_stash(letter_, style_):
        seg, peak, dur = capture(letter_, style_)
        last["peak"], last["dur"] = peak, dur
        return seg, peak, dur

    def feats_stash(seg, dur):
        last["blob"] = feats(seg, dur)
        return last["blob"]

    def roles_now():
        return {tok: [(t.role, t.vector_blob) for t in acoustic.list_for_token(tok)]
                for (tok,) in conn.execute("SELECT DISTINCT token_id FROM acoustic_memory").fetchall()}

    for letter in letters:
        conn.execute("DELETE FROM acoustic_memory WHERE token_id=?", (letter,))   # clean re-train
        conn.commit()
        print(f"--- Letter {letter.upper()} ---")
        for style in STYLES:
            benchmark_trial(letter, style, capture=capture_stash, feats=feats_stash,
                            enrolled=load_all(), matcher=matcher, ask_typed=_ask_typed,
                            enrolled_roles=roles_now())
            store(letter, style, last["blob"], last["peak"])   # slip-loop confirmed -> safe to store
            print(f"    stored {letter.upper()} : {style}   (peak {last['peak']:.3f}, {last['dur']:.2f}s)\n")
        print()

    # ---- PHASE 2: verify & lock each letter against the FULL set ----
    print("----- PHASE 2: test & lock each letter against the full set -----\n")
    locked: list[str] = []
    for letter in letters:
        print(f"--- Letter {letter.upper()} ---")
        passed: set[str] = set()
        for style in STYLES:
            if verify_style(letter, style, capture=capture, feats=feats, load_all=load_all,
                            matcher=matcher, store=store, ask_typed=_ask_typed, roles_fn=roles_now):
                passed.add(style)
        is_locked = evaluate_lock(passed)
        print(f"  Letter {letter.upper()}: passed {len(passed)}/7  "
              f"({', '.join(sorted(passed)) or '-'})  ->  {'LOCKED' if is_locked else 'NOT locked yet'}\n")
        if is_locked:
            locked.append(letter)

    print("=========================================")
    print(f" Done.  Locked: {' '.join(a.upper() for a in locked) or 'none'}  "
          f"({len(locked)}/{len(letters)})")
    print("=========================================")
    print("You can close this window.")
    db.close()


if __name__ == "__main__":
    main()
