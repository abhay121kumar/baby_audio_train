# Baby AI — Application Flow (ASCII) — recognition / producer-consumer

> How the app works as of 2026-06-27 (Rule 8 producer/consumer). Saved on E: per Rule 1.
> The recognition decision lives in ONE producer; two guided consumers call it.
>
> ⚠️ **ON-SCREEN FORMAT NOTE (2026-07-03):** the console strings below (`=== Recognizing letter A
> (attempt 1/3) ===`, `Speak: A`, 3-attempt) are the HISTORICAL recognize format and are SUPERSEDED
> for all recognition capture/measurement by the **BENCHMARK format** (`run_benchmark.ps1` /
> `train_letters --benchmark`) — see [baby_ai_live_voice_test_format.md](baby_ai_live_voice_test_format.md).
> The producer/consumer *data flow* diagrams here are still accurate; only the display wording moved.

## 1. Big picture — one producer, two consumers
```
                     ENROLLMENT  (one-time, your voice)
                     scripts/enroll_letters.py   -- speak each letter 5x
                                |
                                |  store MFCC + dMFCC + CMN templates (N=5 / letter)
                                v
                   +---------------------------------+
                   |        baby_state.db  (E:)      |
                   |       table: acoustic_memory    |
                   |        A x5    M x5    O x5      |
                   +----------------+----------------+
                                    |  load templates into RAM (read-only)
                                    v
           +====================================================+
           |          SHARED PRODUCER   (single source)         |
           |          core/domain/recognition.py                |
           |          recognize(features, enrolled, matcher)    |
           |          -> winner letter, distances, accept/reject|
           +==========================+=========================+
                consumed by           |          consumed by
           +----------------+---------+---------+----------------+
           |                                                     |
           v                                                     v
+------------------------------+              +------------------------------+
|  CONSUMER 1 - VALIDATION     |              |  CONSUMER 2 - PRODUCTION     |
|  scripts/recognize_letters.py|              |  scripts/run_baby.py         |
|  WHO runs it : Claude        |              |  WHO runs it : YOU           |
|  launcher    : run_recognize |              |  launcher    : run_baby.ps1  |
|  log : logs/recognize-<ts>.log|             |  log : logs/session-<ts>.log |
+------------------------------+              +------------------------------+
        Claude validates here  ---- same producer ---->  then you run this
```

## 2. Runtime flow — one attempt (loops 3x per letter)
```
  YOU                              ONE ATTEMPT
   |
   |   <--- "=== Recognizing letter A (attempt 1/3) ==="
   |   <--- "Speak:  A"   /   "Press Enter when ready..."
   |  press Enter, say "A"
   v
 [ MICROPHONE ]
   |  raw audio frames
   v
 +-------------------------------------------------------------+
 | 1. CAPTURE        (shared: enroll_letters._record/_analyze) |
 |    _record(1.8s)   live meter, input gain x5                 |
 |    _analyze()      trim to speech; reject if peak < 0.012    |
 +----------------------------+--------------------------------+
                              |  clean PCM segment  (or "too quiet" -> redo)
                              v
 +-------------------------------------------------------------+
 | 2. FEATURES   (infrastructure/acoustic : MfccDtwMatcher)    |
 |    peak-normalize -> MFCC(13) + dMFCC(13) + CMN             |
 +----------------------------+--------------------------------+
                              |  feature blob (26 dims / frame)
                              v
 +-------------------------------------------------------------+
 | 3. PRODUCER   (core/domain/recognition.recognize)          |
 |    each letter: min DTW distance over its 5 templates       |
 |    sort ascending   ->   winner = nearest                   |
 |    accept = best <= 35      close = (2nd - 1st) < 1.5       |
 +----------------------------+--------------------------------+
                              |  RecognitionResult
                              v
 +-------------------------------------------------------------+
 | 4. SHOW + COMPARE   (consumer)                             |
 |    "Nexa heard: A"   "Top matches: A->13  O->15  M->20"     |
 |    accept -> "type what you said" -> MATCH / MISMATCH       |
 |    reject -> "say again"  (redo, attempt not burned)        |
 +-------------------------------------------------------------+
                              |
                              v   after 3 attempts -> "Letter A: 3/3 matched"
                       next letter ...  ->  final summary  "Matched: 8/9"
```

## 3. Layers (+ the kept autonomous child)
```
  IMPORT DIRECTION:  scripts/app  -->  modules / infrastructure / storage  -->  core  -->  config

  ENTRY POINTS            enroll_letters     recognize_letters     run_baby
                               \                    \                 /
                                \                    v               v
                                 \          core/domain/recognition  (THE PRODUCER)
                                  \                   ^
                                   \                  |  calls matcher.distance()
                                    +--> infrastructure/acoustic  (MFCC + DTW, pure numpy)
                                         storage/  (SQLite, per-thread connections)

  KEPT, BUT NOT RUN BY run_baby  (the autonomous voice child, for later):
     app/main -> app/bootstrap -> 5 threads:
        T1 session   T4 learning   T5 db-writer   T3 supervisor   T2 mic-callback
     its PerceptionEngine ALSO uses the SAME producer (gated on enrolled templates).
     Reachable only via `python -m app.main` -- fully isolated from the 2 guided consumers.
```

## Legend / key numbers
- Capture: `RECORD_SECONDS=1.8`, `input gain x5`, reject `peak < 0.012`.
- Features: MFCC 13 + delta 13 = 26 dims/frame, peak-norm + CMN (mic-distance / channel robust).
- Producer: per-token min DTW; `accept <= 35` (`DEFAULT_REJECT_DISTANCE`); `close < 1.5` (`DEFAULT_CLOSE_MARGIN`).
- Templates: `N=5` per letter; loaded once into RAM (read-only) -> no per-recognition DB read.
- Consumers: `3` attempts/letter; blank-Enter retry x3; reject = "say again" (doesn't burn an attempt).
- One-line summary: capture + features feed the ONE `recognize()` producer; the test and run_baby
  call it identically and differ only in who runs them + which log they write.
```
