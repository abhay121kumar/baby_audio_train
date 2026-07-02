# Baby AI — Low-Level System Design (LLD v1.2 — FINAL FREEZE)

> Canonical low-level design. Design-only, implementation-ready (textual signatures, no production code).
> v1.0 frozen 2026-06-25; v1.1 strict-review resolution; v1.2 final freeze (L13–L15 precision patches, same day). **Approved for implementation — Rule L7 gate open.**
> Governing specs (read these for authority): RGS v1.1, HLD v1.0, TS v1.0. Where this LLD adds rules they are numbered **L#**.
> Compliance principle: every feature below was designed rule-first. Each section lists the frozen rules it must not violate.

---

## Change Log v1.0 → v1.1 (strict-review resolution)

Nine review issues resolved rule-first (not blind agreement):

1. **Event Queue CRITICAL overflow blocked T1 — ADOPTED (Rule L8).** Correct catch: block-with-timeout on T1 violates HLD §23 / NFR ≤500 ms. Now non-blocking. See §4.
2. **AWAITING_CORRECTION wall-timer race — ADOPTED (Rule L9).** Replaced timer with lazy event-driven expiry; separated the two distinct "windows". See §8.1, §12.
3. **Drop the T4 LearningEngine thread — REJECTED (with reason).** Frozen HLD §4 (cold path async), §6.6 ("Cold lane only. Never blocks user interaction"), §15 ("event-driven, async, bounded") and RGS §14/§26 mandate learning on a separate async lane. Collapsing it onto T1 moves learning onto the hot path — a direct violation, and the **Inviolable Rule** forbids weakening a fail-safe layer for a micro-optimization. The handoff is a single non-blocking enqueue (guaranteed by L8); decay sweeps + Phase-2 LLM dialogue are NOT microsecond work. Thread kept. See §3.
4. **TTS playback on T1 starves event reaction — PARTIALLY ADOPTED (Rule L10 + `critical_pending`).** During SPEAKING the mic is muted (Rule 35) so mic/device-input events can't matter mid-speech, and the only ≤200 ms-critical reaction (interrupt) is already handled. Added a `critical_pending` wake flag so playback also aborts within one ~50 ms block on CRITICAL device failure; a dedicated T6 playback worker stays the documented escalation. See §3, §8.2, §11.
5. **Audio Queue too small — ADOPTED.** Default 50 → **100 frames (~2 s)**; RAM cost ~64 KB. See §4.
6. **No RAM-pressure degradation — ADOPTED (Rule L11).** See §11.1.
7. **Template replacement loses diversity — ADOPTED.** Now role-aware utility (quality + diversity), not pure lowest-quality. See §10.4.
8. **DTO versioning — PARTIALLY ADOPTED.** Added `version` to EventDTO (crosses the async Event-Queue boundary). PerceptionDTO deliberately excluded: it never crosses a thread (Perception runs on T1, §3) nor persists, so it needs no wire version. PersistenceIntentDTO/AcousticTemplateDTO already versioned. See §6.
9. **No shutdown SLA — ADOPTED (Rule L12).** ≤5 s budget; forced path still must not kill an in-flight commit (HLD §18). See §15.

### New rules (L8–L12)
- **Rule L8 — Event Queue critical overflow is non-blocking.** Producer emit (`try_put`) NEVER blocks T1. PriorityEventQueue reserves capacity for CRITICAL (default 64 of 256); SOFT events use only the remainder. On full: evict lowest-priority SOFT; if the CRITICAL region is genuinely full, coalesce duplicate CRITICALs by key, else set health=DEGRADED + log (systemic-stall signal) — but never wait on T1.
- **Rule L9 — Event-driven (lazy) correction window.** No timer thread. AWAITING_CORRECTION is exited only on the next event (correction / normal input / interrupt); elapsed = `now − state_entered_ms` is evaluated lazily at that poll. The 500–1000 ms figure (RGS §24) is the CorrectionParser debounce window for a *single* correction utterance, NOT a state timeout — these are now distinct.
- **Rule L10 — Optional TTS worker escalation.** Keep playback on T1 (chunked, interrupt- and critical-aware). Introduce a dedicated T6 playback worker only if a benchmarked TTS engine's synth/playback blocks beyond one ~50 ms chunk (gated by Rule L5).
- **Rule L11 — Memory-pressure degradation.** Sampled RSS vs the ≤4 GB NFR ceiling: ≥80% (warning) → shrink optional caches + queue headroom; ≥90% (critical) → health=DEGRADED safe-mode (drop SOFT events, pause acoustic-template growth, disable optional caches). Maps onto existing HealthState/FailureReason (Rule 60).
- **Rule L12 — Shutdown SLA ≤5 s.** Graceful shutdown budgeted ≤5 s; on expiry, force-stop input + stop accepting new work + flush only critical/in-flight writes. The forced path MUST allow an already-started atomic commit to finish (HLD §18) — it never kills a commit mid-flight.

## Change Log v1.1 → v1.2 (final freeze — precision patches)
- **Rule L13 — `critical_pending` ownership.** Only **T3 (AudioSupervisor)** may *set* it; only **T1 (SessionManager)** may *clear* it, and only after the corresponding CRITICAL EventDTO has been consumed AND the recovery transition has completed. Lifecycle: `T3 set → T1 sees during playback → abort speech → process event → transition → T1 clear`. Removes the stuck-flag race (immediate-abort on next playback).
- **Rule L14 — Hard CRITICAL reservation invariant.** `PriorityEventQueue` enforces `soft_count ≤ 192 ∧ critical_count ≤ 64 ∧ total ≤ 256`. A SOFT insertion is rejected once the SOFT region is full **even if total < 256** — otherwise the reserved CRITICAL slots are only conceptual. (Makes Rule L8 real at the implementation level.)
- **Rule L15 — Queue capacities immutable at runtime.** All 3 queue capacities are fixed after bootstrap (preserves RGS §20 "fixed overflow policy" + TS determinism). Memory-pressure mitigation (L11) may ONLY: drop SOFT events earlier, pause acoustic-template growth, disable optional caches. It may **never** resize, migrate, or re-policy a queue at runtime.

### Implementation rules (enforced in code/tests)
- **Rule I1 — No concrete adapter imports outside `infrastructure/` and `app/`.** Vendor/hardware libs (`sounddevice`, `whisper`/`faster_whisper`, `sqlite3`, `pyttsx3`/`piper`, `psutil`, `numpy`, OS APIs) may be imported ONLY under `infrastructure/` and `app/container.py`. `core/` and `modules/` import abstractions only (Rule T9/DIP). Enforced by `tests/unit/test_architecture_boundaries.py`.
- **Rule I2 — Persist enum `.value`, never `.name`.** All enums are `StrEnum`; the wire/DB representation is the stable `.value`. A `.name` rename must never change persisted data. Repositories coerce via a `_ev()` helper. Read-back reconstructs with `Enum(value)`.
- **Rule I3 — Internal import-graph direction enforced** (extends I1, drift sentinel): allowed edges only `app → {modules, infrastructure, storage, core, config}`, `modules → {core, config}`, `infrastructure → {core, config}`, `storage → {core, config}`, `core → {config}`, `config → {}`. Forbids `core→infrastructure/modules`, `modules→app/infrastructure/storage`, etc. Enforced in `test_architecture_boundaries.py`.
- **Phase-4 test hardening (adopted from review):** (1) randomized invariant tests for domain math (EMA∈[0,1], monotonic under success, forgetting floor); (2) DTO-immutability test (all `core.dto` dataclasses `frozen=True`); (3) thread-ownership debug assertions to be added with the threads in Phase 4B (`critical_pending`: only T3 sets / T1 clears — Rule L13; persistence queue consumed only by T5); (4) import-graph test (Rule I3).
- **Rule I4 — Centralized SQLite retry classifier.** One function `is_retryable_sqlite_error(exc)` decides retryability (transient = "locked"/"busy"); no ad-hoc string matching scattered in writer logic. (`storage/dbwriter`.)
- **Rule I5 — DBWriter bounded batch.** A single transaction covers at most `max_batch` (default 128) intents; the writer loops over chunks. Bounds lock-hold time, memory, and shutdown latency during a lock storm.
- **Rule I6 — Pending-retry slot merge semantics.** On failed batch: coalescible intents merge into the slot last-wins per key; non-coalescible (event history) are appended; the slot is bounded (`pending_max`, default 1024) — under sustained failure oldest are dropped and health stays DEGRADED. No silent overwrite.
- **Rule I7 — SessionManager is side-effect thin.** SessionManager coordinates only: receive → route → call a collaborator (brain/parser/response/speaker/event-sink) → transition state. It must NOT compute EMA, parse language, or touch the DB (SRP; Rule 61; HLD §6.1).
- **Rule I8 — Duplex isolation is exception-safe.** Playback is `suspend_input() → try: speak() → finally: clear_buffers(); resume_input()`. The mic must resume even if synth/playback raises (no dead-mic).
- **Rule I9 — Active-speech ownership.** SessionManager owns `active_response` (the act currently being spoken); set before `speak()`, cleared in the `finally` (so on complete / interrupt / device failure / exception). No stale reference survives a speech.
- **Rule I10 — Routing precedence in AWAITING_CORRECTION.** (1) explicit correction marker (`is_correction_cue`) → correction; (2) new-lesson intent (`is_new_lesson_intent`) → normal lesson; (3) bare token → correction. Classification is done upstream in Perception (SM stays thin — I7); SM only reads the boolean signals.
- **Rule I11 — LearningEngine updates are atomic per correction event.** All intents (mastery + confusion + …) are computed into locals first; emission is all-or-nothing. A compute failure emits nothing (counted in `failed_events`) — never a partial update that diverges symbolic/acoustic memory.
- **Rule I12 — Confusion map is directional.** Key = `(predicted_token, correct_token)` (e.g. `("E","A")` = "predicted E when truth was A"). Never auto-mirror — confusion is asymmetric.
- **Rule I13 — LearningEngine duplicate-event guard.** Each correction event carries `event_id`; T4 keeps a bounded LRU of recent ids (default 256) and ignores replays/retries (prevents mastery/confusion amplification). A *failed* event is NOT remembered, so a genuine retry can still apply.
- **Rule I14 — `failed_events` (and processed/duplicate) must be observable.** Exposed via `LearningEngine.metrics() → LearningMetricsDTO(processed_events, failed_events, duplicate_events)` for health/diagnostics — no silent degradation.
- **Rule I15 — Canonical token normalization.** One function `core.domain.tokens.normalize_token()` (trim, lowercase, strip punctuation) is the single path producing a token identity, used for perception guesses, correction targets, mastery keys, acoustic token_ids. Presentation casing is a separate ResponseEngine concern.
- **Rule I16 — Negation scope is local.** `not` applies only to the immediately following token. An asserted token abutting a negated token with no delimiter (e.g. `"not A B"`) is ambiguous → **INCOMPLETE** (frozen choice). `"not A, B"` (delimited) → assert B.
- **Rule I17 — Correction severity mapping.** MINOR = bare token (no cue); MODERATE = single cue ("No, A" / "Wrong, B"); SEVERE = ≥2 cues or an emphatic word ("No, wrong, it's B" / "Absolutely not A, B"). Emphatic words count for severity but are not content tokens.
- **Rule I18 — ChildBrain is policy-only, memory read-only.** It may read state/mastery/confusion and its own RAM cognition (current token, emotion) and choose an act; it must NOT mutate persistence, update learning, touch the DB, or emit write intents. Enforced structurally by the import-graph test (modules → core/config only).
- **Rule I19 — Confusion hysteresis.** ChildBrain enters EXPRESS_CONFUSION at `confusion ≥ 0.50` and exits only at `< 0.40`; in the 0.40–0.50 band it holds its current mode (no thrash). Latched per current token in RAM.
- **Rule I20 — Mastery band precedence (epsilon-aware).** Evaluate in order: confident `m ≥ 0.85`, else curious `0.40 ≤ m < 0.85`, else trying `m < 0.40`. Comparisons use an epsilon (`1e-9`) so boundary values are stable, not flaky.
- **Rule I21 — Memory-aware greeting (session continuity).** If cognition/context carries prior-session memory (`last_practiced_token`), ChildBrain emits `GREET_WITH_MEMORY` (e.g. "Hi teacher! Yesterday we practiced A."); else plain `GREET`. Preserves the living-child feel (RGS §7, Rule 3).
- **Rule I22 — ResponseEngine formats, never decides policy.** It chooses wording/phrasing/emotion rendering and declares `response_type` (Rule 64); it must NOT decide what to teach, whether confused, or whether a correction is needed (that is ChildBrain). It reads no mastery/confusion/DB — consumes only the DecisionDTO.
- **Rule I23 — Deterministic template selection.** Response template variety is chosen via an injected seeded RNG; with no RNG the selection is index 0 (fully deterministic). No global/wall-clock randomness — reproducible + snapshot-testable.
- **Rule I24 — Fixed `tts_meta` schema.** Exactly `{emotion, interruptible, priority, speech_rate}`. Stable contract for future TTS adapters; `interruptible` supports Rule 38, `speech_rate`/`emotion` drive prosody.
- **Rule I25 — Response verbosity guard.** Normal acts ≤12 words; memory-aware greet ≤20 words. Longer requires an explicit `allow_long` flag (else `ValueError`). Protects the baby personality (RGS §7).
- **Rule I26 — AudioSupervisor owns the retry schedule exclusively.** `retry_attempt`, `next_retry_at`, backoff state live ONLY in AudioSupervisor (RGS §24: 2/4/8/16 s). No adapter (mic/speaker/PortAudio wrapper) may hold reconnect policy.
- **Rule I27 — Retry jitter is optional and AudioSupervisor-applied.** Base schedule 2/4/8/16 s; optional ±ratio jitter (default `jitter_ratio=0` → off → deterministic tests) applied only by AudioSupervisor via an injected RNG. Avoids synchronized reconnect storms when multiple devices are added later.
- **Rule I28 — Supervisor diagnostics snapshot.** `AudioSupervisor.metrics() → AudioSupervisorMetricsDTO(reconnecting, retry_attempt, critical_pending, last_failure_reason)` for logs/CLI/chaos observability.
- **Rule 1 in L5 phase.** Engine benchmarks MUST run in the E-drive venv with `PIP_CACHE_DIR`/`HF_HOME`/`TORCH_HOME`/`XDG_CACHE_HOME` redirected to `E:\...\.venv\cache` (see `scripts/bench/setup_env.ps1`). No model/package may land on C:.

---

## 1. Purpose & Scope

### In scope
Class-level / contract-level design for all 6 core modules + 4 supporting services: responsibilities, thread affinity, owned state, public method signatures, DTOs, enums, interface contracts, DB schema (DDL), key algorithms, sequence flows, failure semantics, startup/shutdown sequencing.

### Out of scope
- Production code files (Rule L7 — code only after LLD review).
- Concrete STT/TTS engine selection (Rule L5/L6 — benchmark-driven later).
- LLM integration (Phase 2 per RGS §27).

### Non-negotiable invariants this LLD encodes (source rules in parentheses)
1. Modules communicate ONLY via DTOs / queues / contracts; no cross-module state mutation; no shared mutable memory (HLD §8, RGS §26).
2. Exactly **3 bounded queues**, fixed overflow policy each (RGS §19–20).
3. **Single DB writer** thread, one writable connection; writes are **semantic intents, not SQL** (Rule 53/59).
4. Hot path non-blocking ≤500 ms; no blocking DB in hot path; callback thread minimal (HLD §23, NFR §23).
5. **Interrupt ≤200 ms via dedicated priority channel**, NOT the event queue (HLD §18, Rule 38).
6. **Hard Duplex Isolation** (Rule 35): suspend_input → playback → clear_buffers → resume_input.
7. **IClock injectable**, no `time.time()`; core depends only on interfaces (Rule T9/T10/T12).
8. **LearningEngine never parses language** — CorrectionParser does (Rule 61).
9. Health states ≠ session states (Rule 60); learning updates reversible (RGS §26); acoustic memory bounded N=5, no raw-audio archival (RGS §17, Rule 30).
10. No business logic in `main.py`; DB access only via repositories (RGS §26).

---

## 2. Repository Structure (feature-based — RGS §21)

```
baby_ai/
  app/
    main.py                 # entrypoint: ONLY bootstrap/wiring (Rule 26 — no business logic)
    container.py            # composition root / dependency injection graph
    bootstrap.py            # ordered startup + shutdown sequencing
    lifecycle.py            # thread lifecycle manager (start/join/health)
  core/                     # PURE domain. No hardware/vendor imports (Rule T9)
    contracts/              # interfaces (Protocols)
      clock.py              # IClock
      audio_io.py           # IAudioInput, IAudioOutput
      stt.py                # ISTT
      tts.py                # ITTS
      acoustic.py           # IAcousticMatcher
      database.py           # IDatabase + repository interfaces
      queues.py             # IQueue[T]
    dto/                    # all DTOs (immutable dataclasses, frozen=True)
    enums/                  # all enums
    domain/                 # pure logic, no IO
      mastery.py            # EMA, adaptive weight
      forgetting.py         # time + interference decay
      fusion.py             # confidence fusion + zone classification
      transitions.py        # session-state transition table
  modules/
    session_manager/        # orchestrator (main thread)
    audio_engine/           # mic/speaker/light-VAD (callback thread)
    perception/             # STT + acoustic + fusion + cue detect
    child_brain/            # RAM-only cognition
    response_engine/        # response generation + typing
    learning_engine/        # cold-path learning (own thread)
    correction_parser/      # language → CorrectionDTO (Rule 61)
    audio_supervisor/       # device health/reconnect (own thread)
  infrastructure/
    audio_io/               # sounddevice/PortAudio adapters (IAudioInput/Output)
    stt/                    # ISTT adapters (deferred engine — Rule L6)
    tts/                    # ITTS adapters (deferred engine — Rule L6)
    acoustic/              # MFCCDTWMatcher (IAcousticMatcher — Rule L4)
    clock/                  # SystemClock + FakeClock (IClock — Rule T10)
    queues/                 # BoundedQueue, PriorityEventQueue, InterruptChannel
  storage/
    schema.sql              # DDL + PRAGMAs
    connection.py           # IDatabase impl (writer + read-only pool)
    dbwriter/               # DBWriter thread + coalescer (single writer — Rule 59)
    repositories/           # repository implementations (Rule 26)
    migrations/
  config/                   # config loader, typed settings, capacities
  scripts/                  # benchmarks (Rule L5), tooling
  tests/
    unit/ integration/ e2e/ chaos/ fixtures/audio/{clean,noisy,edge}/
```

**Rule check:** `app/main.py` contains only wiring (Rule 26). All vendor libs (`sounddevice`, `whisper`, `sqlite3`) live under `infrastructure/` + `storage/`; `core/` imports none (Rule T9).

---

## 3. Thread Model (Rule L1; HLD §23; Rule 38)

Six long-lived threads. Ownership is explicit; each thread mutates only its own state.

| # | Thread | Owns | Responsibility | Rules |
|---|--------|------|----------------|-------|
| T1 | **Main / SessionManager** | session_state, health_state, interaction_context | Orchestration loop; drives hot path Perception→Brain→Response→Output synchronously; emits cold-path events | HLD §6.1, §4 |
| T2 | **Audio Callback** (PortAudio-owned) | nothing (stateless) | Receive frames → light VAD → enqueue AudioFrameDTO. Ultra-minimal, no DB/alloc-heavy work | HLD §6.2, §23 |
| T3 | **Audio Supervisor** | device health view | Monitor device, reconnect backoff 2/4/8/16 s, emit device events | HLD §7.2 |
| T4 | **LearningEngine** | RAM learning scratch (streamed, never accumulated) | Consume Event Queue → mastery/decay/acoustic updates → emit PersistenceIntentDTO | HLD §6.6 |
| T5 | **DBWriter** | the single writable SQLite connection | Consume Persistence Queue, coalesce + batch + retry, serialize writes | Rule 59, HLD §7.1 |
| T7 | **Interrupt Listener** | nothing | Listen ESC → set interrupt Event + push InterruptSignal on priority channel | Rule 38, HLD §18 |

T6 (TTS worker) intentionally omitted in v1 (Rule L10): playback runs as chunked blocks on T1 checking BOTH the interrupt Event and a `critical_pending` flag between blocks (≤200 ms / one-block granularity), so a separate thread is not required (escalate to T6 only if a benchmarked TTS engine blocks beyond a chunk — Rule L5/L10).

**T4 retained as a dedicated thread (Issue 3, rejected):** frozen HLD §4/§6.6/§15 + RGS §14/§26 mandate learning on the async cold lane that "never blocks user interaction". Collapsing learning onto T1 would put it on the hot path — a rule violation. The cost T4 adds is one non-blocking enqueue (Rule L8), not latency.

### Design decision — Perception runs ON T1 (not its own thread)
**RCA / justification:** "Exactly 3 queues" is frozen (RGS §19), so Perception may NOT have a 4th handoff queue, and a cross-thread call into SessionManager's mutable state would risk a race. Because Duplex Isolation guarantees the mic is muted during THINKING/SPEAKING, audio is only produced while LISTENING — so there is no concurrency benefit to a separate perception thread. Therefore: the **Audio Queue decouples the realtime callback (T2 producer) from perception (logical consumer)**, and SessionManager invokes `PerceptionEngine` on T1 while draining the Audio Queue. Hot path stays single-threaded and deterministic (matches TS unit-test determinism, Rule T1; "callback thread minimal", HLD §23).
*Alternative (documented, not chosen):* dedicate a perception thread that delivers a finalized `PerceptionDTO` to SessionManager via a thread-safe sync call. Rejected for v1 to keep the hot path deterministic and test-simple.

### Thread-safety rules
- Cross-thread data passes **only** through the 3 bounded queues or the interrupt channel — never by shared mutable objects (HLD §8). DTOs are frozen/immutable.
- `health_state` is written only by T1; other threads request changes by emitting EventDTOs (Rule 60 keeps health off the session path).
- The single writable DB connection is touched **only** by T5 (Rule 59). Read-only connections are per-thread, opened `mode=ro`.

---

## 4. Queue Specifications (RGS §19–20; HLD §9)

All bounded. Capacities live in `config/` (tunable); defaults below.

| Queue | Impl | Producer → Consumer | Payload DTO | Capacity (default) | Overflow policy |
|-------|------|--------------------|-------------|--------------------|-----------------|
| **Audio Queue** | `BoundedQueue` | T2 callback → T1 perception | `AudioFrameDTO` | **100 frames (~2 s @20 ms)** | **drop oldest** (fresh > stale). Larger buffer absorbs CPU hiccups (Defender/IDE spikes); ~64 KB RAM (Issue 5) |
| **Event Queue** | `PriorityEventQueue` | T1 / T3 → T4 | `EventDTO` | 256 (64 reserved CRITICAL) | **priority-aware, non-blocking (Rule L8)**: SOFT uses ≤192; on full evict lowest-priority SOFT; CRITICAL never blocks T1 — if CRITICAL region full, coalesce duplicates by key else health=DEGRADED + log. **No wait on the hot path.** |
| **Persistence Queue** | `BoundedQueue` + coalescer | T4 → T5 | `PersistenceIntentDTO` | 512 | **batch + coalesce** by `coalesce_key`; never coalesce non-coalescible (corrections_log, session_history) |

**Interrupt channel** is NOT one of the 3 queues (Rule 38): it is a `threading.Event` plus a 1-slot `InterruptChannel` (latest-wins). See §11.

**Hard reservation invariant (Rule L14):** `PriorityEventQueue` enforces `soft_count ≤ 192 ∧ critical_count ≤ 64 ∧ total ≤ 256`; SOFT is rejected once the SOFT region is full even if `total < 256`. **Capacities are immutable after bootstrap (Rule L15)** — never resized at runtime.

`IQueue[T]` contract:
```
class IQueue(Protocol[T]):
    def put(self, item: T, timeout_ms: int | None = None) -> bool      # False if dropped/timed-out
    def get(self, timeout_ms: int | None = None) -> T | None
    def try_put(self, item: T) -> PutResult                            # ACCEPTED | DROPPED_OLDEST | COALESCED | REJECTED
    def qsize(self) -> int
    def close(self) -> None
```

CRITICAL EventTypes (priority-aware): MANUAL_INTERRUPT, CORRECTION_VALIDATED, DEVICE_FAILURE, TOKEN_MASTERED.
SOFT EventTypes: METRICS, CHECKPOINT.

---

## 5. Enums (core/enums)

```
SessionState   = BOOTING | LISTENING | THINKING | SPEAKING | RECONNECTING | AWAITING_CORRECTION
HealthState    = HEALTHY | DEGRADED | FAILED                          # Rule 60 (orthogonal to SessionState)
FailureReason  = NONE | DEVICE_RECOVERY_FAILED | PERSISTENCE_DEGRADED | STT_UNAVAILABLE | UNKNOWN
SignalType     = NOISE | AMBIGUOUS_SPEECH | VALID_SPEECH              # Rule 58
IntentType     = CORRECTION | NORMAL_INPUT                            # HLD §14
CorrectionStatus = VALID | INCOMPLETE | CONTRADICTORY                 # RGS §24
ResponseType   = EVALUATABLE | NON_EVALUATABLE                        # HLD §13
DecisionType   = REPEAT_TOKEN | ASK_REPEAT | PRAISE | GREET | ACK_CORRECTION | IDLE
ErrorSeverity  = MINOR | MODERATE | SEVERE                            # drives adaptive weight (RGS §8)
EventType      = MANUAL_INTERRUPT | CORRECTION_VALIDATED | TOKEN_MASTERED | DEVICE_FAILURE
               | DEVICE_RECOVERED | UTTERANCE_OBSERVED | METRICS | CHECKPOINT | SHUTDOWN
EventPriority  = CRITICAL | SOFT
PersistOp      = UPDATE_TOKEN_MASTERY | UPSERT_ACOUSTIC_TEMPLATE | INSERT_CORRECTION_LOG
               | UPDATE_CHILD_STATE | UPSERT_CONFUSION | INSERT_SESSION_HISTORY
FeatureType    = MFCC                                                 # extensible (Rule L3); EMBEDDING reserved
PlaybackOutcome = COMPLETED | INTERRUPTED | FAILED
```

---

## 6. DTO Definitions (core/dto — all `@dataclass(frozen=True)`, immutable; HLD §8)

```
AudioFrameDTO:
    seq: int
    pcm: bytes                      # PCM16 mono; numpy stays in infrastructure
    sample_rate: int
    captured_at_ms: int             # from IClock (Rule T10)
    energy: float
    vad_is_speech: bool             # light VAD result (HLD §10)

UtteranceDTO:
    utterance_id: str
    pcm: bytes
    sample_rate: int
    start_ms: int
    end_ms: int
    duration_ms: int

MatchResultDTO:                     # IAcousticMatcher output (Rule L4)
    token_id: str | None
    distance: float
    confidence: float               # 0..1, distance→confidence
    matched_template_id: str | None
    feature_type: FeatureType
    feature_version: int            # Rule L3

STTResultDTO:                       # ISTT output
    text: str
    confidence: float
    started_ms: int
    latency_ms: int

PerceptionDTO:                      # PerceptionEngine output (Rule 58 — carries signal_type)
    utterance_id: str
    raw_text: str
    stt_confidence: float
    acoustic_match: MatchResultDTO | None
    fusion_confidence: float
    signal_type: SignalType         # SessionManager consumes THIS, not raw thresholds (Rule 58)
    token_guess: str | None
    is_correction_cue: bool         # Layer-1 cue flag (HLD §14)
    captured_at_ms: int

CorrectionDTO:                      # CorrectionParser output → LearningEngine (Rule 61)
    intent: IntentType
    status: CorrectionStatus
    correct_token: str | None
    predicted_token: str | None
    confidence: float
    severity: ErrorSeverity
    source: str                     # "voice" | "text"
    utterance_ref: str
    created_at_ms: int

DecisionDTO:                        # ChildBrain output
    decision_type: DecisionType
    target_token: str | None
    emotion: str
    reason: str
    context_snapshot: dict          # copy, not a live reference (HLD §8)

ResponseDTO:                        # ResponseEngine output (HLD §5)
    text: str
    response_type: ResponseType     # EVALUATABLE drives Rule 64 transition
    expected_token: str | None
    emotion: str
    tts_meta: dict

EventDTO:                           # Event Queue payload
    version: int                    # = 1, wire schema version (Issue 8 — crosses async boundary)
    event_id: str
    event_type: EventType
    priority: EventPriority
    payload: dict
    created_at_ms: int

PersistenceIntentDTO:               # Persistence Queue payload (Rule 53 — semantic, not SQL)
    version: int                    # = 1
    op: PersistOp
    payload: dict
    intent_id: str
    coalesce_key: str | None        # e.g. "UPDATE_TOKEN_MASTERY:A"
    coalescible: bool               # False for corrections_log / session_history
    created_at_ms: int

AcousticTemplateDTO:                # Rule L3 + RGS §17
    template_id: str
    token_id: str
    feature_type: FeatureType
    feature_version: int
    vector_blob: bytes
    quality_score: float
    role: str                       # normal|fast|emphasized|soft|recent_best
    created_at_ms: int

TokenMasteryDTO:
    token: str
    mastery: float                  # 0..1
    attempts: int
    successes: int
    alpha: float
    last_seen_ms: int

HealthStatusDTO:
    health_state: HealthState
    failure_reason: FailureReason
    since_ms: int

InterruptSignalDTO:
    source: str                     # "ESC"
    requested_at_ms: int

PlaybackResult:
    outcome: PlaybackOutcome
    played_ms: int
```

---

## 7. Interface Contracts (core/contracts — Rule T9, T10, L6)

```
class IClock(Protocol):                                  # Rule T10/T12 — injectable, no time.time()
    def now_ms(self) -> int
    def monotonic_ms(self) -> int
    def sleep_ms(self, ms: int) -> None                  # FakeClock advances virtually in tests

class IAudioInput(Protocol):                             # mic (HLD §6.2)
    def start(self, on_frame: Callable[[AudioFrameDTO], None]) -> None
    def stop(self) -> None
    def suspend(self) -> None                            # Duplex Isolation (Rule 35)
    def resume(self) -> None
    def clear_buffers(self) -> None

class IAudioOutput(Protocol):                            # speaker (HLD §6.2)
    def play(self, pcm: bytes, sample_rate: int, interrupt: InterruptHandle) -> PlaybackResult
    def stop(self) -> None                               # immediate (≤200 ms — Rule 38)

class ISTT(Protocol):                                    # Rule L6 — concrete engine deferred
    def transcribe(self, utterance: UtteranceDTO) -> STTResultDTO

class ITTS(Protocol):                                    # Rule L6
    def synthesize(self, text: str, meta: dict) -> bytes      # → PCM16

class IAcousticMatcher(Protocol):                        # Rule L4
    def extract_features(self, utterance: UtteranceDTO) -> bytes      # vector_blob
    def match(self, features: bytes, templates: list[AcousticTemplateDTO]) -> MatchResultDTO

class IDatabase(Protocol):                               # Rule 59
    def writer_connection(self) -> Connection            # exactly one; used only by DBWriter (T5)
    def readonly_connection(self) -> Connection          # mode=ro, per-thread

# Repository interfaces (DB access only via repositories — Rule 26)
class ITokenMasteryRepo(Protocol):
    def get(self, token: str) -> TokenMasteryDTO | None
    def upsert(self, dto: TokenMasteryDTO) -> None        # writer-side
class IAcousticMemoryRepo(Protocol):
    def list_for_token(self, token: str) -> list[AcousticTemplateDTO]
    def upsert_bounded(self, dto: AcousticTemplateDTO, max_n: int) -> None   # enforces N=5 (RGS §17)
class ICorrectionsLogRepo(Protocol):
    def append(self, dto: CorrectionDTO) -> None          # append-only, never coalesced
class IChildStateRepo(Protocol):
    def load(self) -> dict
    def checkpoint(self, state: dict) -> None
class ISessionHistoryRepo(Protocol):
    def start(self, session_id: str, started_ms: int) -> None
    def finalize(self, session_id: str, ended_ms: int, summary: str, stats: dict) -> None
class IConfusionRepo(Protocol):
    def neighbors(self, token: str) -> list[tuple[str, float]]
    def upsert(self, token_a: str, token_b: str, weight: float, ts_ms: int) -> None
```

---

## 8. Module Designs

### 8.1 SessionManager (T1, orchestrator — HLD §6.1)
Owns: `session_state`, `health_state`, `interaction_context`. Owns NOTHING about speech/learning/DB.
```
run() -> None                                            # main loop
on_frame_available() -> None                             # drains Audio Queue → perception
handle_perception(dto: PerceptionDTO) -> None            # routes by signal_type (Rule 58)
transition(to: SessionState) -> None                     # validated via transitions table
set_health(state: HealthState, reason: FailureReason) -> None   # Rule 60
emit_event(evt: EventDTO) -> None                        # → Event Queue (cold path)
check_interrupt() -> bool                                 # polls interrupt Event between hot-path steps
shutdown() -> None
```
Routing logic (rule-first):
- `signal_type == NOISE` → ignore, stay LISTENING (Zone 1, RGS §13).
- `AMBIGUOUS_SPEECH` → THINKING → ResponseEngine ASK_REPEAT ("Again?") (Zone 2).
- `VALID_SPEECH` → THINKING → ChildBrain.decide → ResponseEngine → SPEAKING.
- After SPEAKING: `response_type == EVALUATABLE` → AWAITING_CORRECTION (Rule 64); else LISTENING.
- In AWAITING_CORRECTION (Rule L9, event-driven — NO timer thread): route correction-cue utterances to CorrectionParser; on VALID correction emit `CORRECTION_VALIDATED` (cold path) then → THINKING; on a normal-input utterance evaluate `now − state_entered_ms` lazily and → THINKING (normal lesson); on interrupt → LISTENING. The 500–1000 ms figure is the CorrectionParser debounce window for one correction utterance (RGS §24), not a state timeout.
**Rule check:** SessionManager never calls STT/DB directly (HLD §6.1); learning is event-driven (HLD §15); interrupt checked between every hot-path step (Rule 38).

### 8.2 AudioEngine (T2 capture + output — HLD §6.2)
```
# capture side (callback thread T2 — minimal)
_on_portaudio_frame(indata, frames, t, status) -> None   # light VAD → AudioFrameDTO → Audio Queue.try_put (drop oldest)
# output side (called on T1 during SPEAKING)
speak(pcm: bytes, sample_rate: int, interrupt: InterruptHandle, critical_pending: Event) -> PlaybackResult   # chunked; checks interrupt AND critical_pending each block
suspend_input() / resume_input() / clear_buffers()       # Duplex Isolation flow (Rule 35)
```
Light VAD = energy gate + min-duration gate (HLD §10). No DB/business/orchestration logic (HLD §6.2). Playback in ~50 ms blocks → interrupt stop ≤200 ms (Rule 38); also aborts within one block if `critical_pending` is set by a CRITICAL device event (Rule L10), so T1 can drain it promptly.

### 8.3 PerceptionEngine (runs on T1 — HLD §6.3)
```
process_frame(frame: AudioFrameDTO) -> PerceptionDTO | None   # None until utterance finalizes
_segment(frames) -> UtteranceDTO                              # deep segmentation (HLD §10)
_classify(stt: STTResultDTO, m: MatchResultDTO|None) -> (float, SignalType)   # fusion (core/domain/fusion)
_detect_cue(text: str) -> bool                               # Layer-1 cue (no/wrong/incorrect)
```
Short-utterance path = STT + acoustic match + fusion; long-utterance path = STT + intent/semantic (RGS §12). Outputs `signal_type` so SessionManager stays threshold-free (Rule 58). Calls only ISTT / IAcousticMatcher (Rule T9).

### 8.4 ChildBrain (T1, RAM-only — HLD §6.4)
```
decide(dto: PerceptionDTO, ctx: InteractionContext) -> DecisionDTO
note_outcome(...) -> None              # updates RAM scratch (weak tokens, recent mistakes, emotion)
snapshot() -> dict                     # immutable copy for checkpoint events
```
RAM-only: current lesson, weak tokens, recent mistakes, emotional context. NO long-term memory (that is DB, HLD §6.4). Phase 1 is rule-based — no LLM (RGS §27).

### 8.5 ResponseEngine (T1 — HLD §5/§13)
```
generate(decision: DecisionDTO) -> ResponseDTO
classify_type(decision: DecisionDTO) -> ResponseType    # EVALUATABLE vs NON_EVALUATABLE (Rule 64)
```
Every response MUST declare `response_type` (HLD §13). EVALUATABLE: repeat/pronunciation attempts. NON_EVALUATABLE: greetings/emotion/conversation.

### 8.6 LearningEngine (T4, cold path — HLD §6.6, Rule 61)
```
run() -> None                          # consume Event Queue, stream (never accumulate — RGS §26)
on_correction_validated(c: CorrectionDTO) -> None        # consumes structured DTO ONLY (Rule 61)
_update_mastery(token, success, weight) -> PersistenceIntentDTO   # EMA (core/domain/mastery)
_apply_decay(...) -> list[PersistenceIntentDTO]          # time+interference (core/domain/forgetting)
_update_acoustic(template: AcousticTemplateDTO) -> PersistenceIntentDTO   # bounded N=5
_emit(intent: PersistenceIntentDTO) -> None              # → Persistence Queue
```
Triggered ONLY by validated correction (HLD §15). Never blocks user interaction. Never parses raw language (Rule 61 — receives CorrectionDTO). Produces semantic intents, never SQL (Rule 53). Updates reversible (RGS §26 — keep prior value in payload).

### 8.7 CorrectionParser (supporting — HLD §7.3, Rule 61)
```
parse(dto: PerceptionDTO, ctx: InteractionContext) -> CorrectionDTO
_layer1_cue(text) -> bool              # keyword cues
_layer2_validate(...) -> (IntentType, CorrectionStatus, correct_token)
```
Extracts corrected token, detects contradictions → status VALID|INCOMPLETE|CONTRADICTORY. In AWAITING_CORRECTION correction bias increases (HLD §14). Only the final stable correction within the 500–1000 ms window is forwarded (RGS §24).

### 8.8 Audio Supervisor (T3 — HLD §7.2)
```
run() -> None                          # monitor device heartbeat/errors; NEVER runs in callback (HLD §7.2)
on_device_error(err) -> None           # → DEVICE_FAILURE event; SessionManager → RECONNECTING
_reconnect() -> bool                   # backoff 2/4/8/16 s (RGS §24)
```
On exhausted retries: emit health FAILED with `DEVICE_RECOVERY_FAILED` (Rule 60).

### 8.9 DBWriter (T5 — Rule 59, HLD §7.1)
```
run() -> None                          # consume Persistence Queue
_coalesce(batch) -> list[intent]       # by coalesce_key; state-updates only (HLD §17)
_apply(intent) -> None                 # via repositories (Rule 26)
_retry(intent) -> None                 # busy_timeout → app retry → pending retry slot (HLD §17)
```
Exactly one writable connection (Rule 59). Coalescing allowed for state updates, NOT for event history (HLD §17). Interrupt cannot kill an in-flight commit (HLD §18).

---

## 9. Database Schema (storage/schema.sql — RGS §16/§23, HLD §16)

```sql
PRAGMA journal_mode = WAL;
PRAGMA busy_timeout = 3000;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS child_state (        -- singleton derived checkpoint
    id              INTEGER PRIMARY KEY CHECK (id = 1),
    current_stage   TEXT NOT NULL,
    emotional_ctx   TEXT,                        -- JSON
    checkpoint      TEXT,                         -- JSON (reversible snapshot)
    updated_ms      INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS token_mastery (
    token       TEXT PRIMARY KEY,
    mastery     REAL NOT NULL DEFAULT 0.0,
    attempts    INTEGER NOT NULL DEFAULT 0,
    successes   INTEGER NOT NULL DEFAULT 0,
    alpha       REAL NOT NULL DEFAULT 0.3,
    last_seen_ms INTEGER NOT NULL,
    updated_ms  INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS corrections_log (    -- append-only, NEVER coalesced (HLD §17)
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms         INTEGER NOT NULL,
    predicted     TEXT,
    correct_token TEXT,
    confidence    REAL,
    severity      TEXT,
    status        TEXT,
    session_id    TEXT
);

CREATE TABLE IF NOT EXISTS session_history (    -- append-only
    session_id       TEXT PRIMARY KEY,
    started_ms       INTEGER NOT NULL,
    ended_ms         INTEGER,
    summary          TEXT,
    tokens_practiced TEXT,                       -- JSON
    stats            TEXT                         -- JSON
);

CREATE TABLE IF NOT EXISTS acoustic_memory (    -- bounded N=5 per token (RGS §17); features only (Rule 30)
    template_id     TEXT PRIMARY KEY,
    token_id        TEXT NOT NULL,
    feature_type    TEXT NOT NULL,               -- Rule L3
    feature_version INTEGER NOT NULL,            -- Rule L3
    vector_blob     BLOB NOT NULL,               -- distilled features, NEVER raw audio (Rule 30)
    quality_score   REAL NOT NULL,
    role            TEXT,
    created_ms      INTEGER NOT NULL,
    FOREIGN KEY (token_id) REFERENCES token_mastery(token)
);
CREATE INDEX IF NOT EXISTS idx_acoustic_token ON acoustic_memory(token_id);

CREATE TABLE IF NOT EXISTS token_confusion (    -- interference map (RGS §9, HLD §15)
    token_a    TEXT NOT NULL,
    token_b    TEXT NOT NULL,
    weight     REAL NOT NULL,
    updated_ms INTEGER NOT NULL,
    PRIMARY KEY (token_a, token_b)
);
```
**Rule check:** WAL + busy_timeout=3000 + synchronous=NORMAL + foreign_keys=ON (RGS §23, HLD §16); no raw audio column (Rule 30); N=5 enforced in `IAcousticMemoryRepo.upsert_bounded` (RGS §17).

---

## 10. Algorithm Specs (core/domain — pure, IClock-injected, no IO; Rule T9/T10)

### 10.1 Mastery EMA (RGS §6)
`M_new = α·X + (1−α)·M_old`, X∈{0,1}. Adaptive weight `α = clamp(base + k_conf·conf + k_sev·severity, 0.1, 0.5)` (RGS §8 bounds 0.1≤w≤0.5; factors = prediction confidence, correction quality, error severity). Recent performance weighted more.

### 10.2 Forgetting (RGS §9, Rule 22)
- Time decay: `M ← M · exp(−λ_t · Δt)` with Δt = now − last_seen (IClock). λ_t tuned slow.
- Interference decay: for each confusion neighbor n with weight w: `M ← M − λ_i · w · activity(n)`.
- **Hard constraint (Rule 22):** effective forgetting rate ≤ learning_rate / 5 (learning 5–10× faster). Asserted in unit tests (TS §4).

### 10.3 Confidence fusion + zones (RGS §13, §12)
`fusion = w_stt·stt_conf + w_ac·acoustic_conf` (short utterances weight acoustic higher; long weight STT). Zone map → SignalType: `<0.15 → NOISE`, `0.15–0.50 → AMBIGUOUS_SPEECH`, `>0.50 → VALID_SPEECH`.

### 10.4 Acoustic template replacement (RGS §17)
Keep ≤5 per token. New template: if count<5 append; else **role-aware utility eviction (Issue 7)** — `utility = quality_score + diversity_bonus`, where `diversity_bonus` rises with DTW distance to the nearest existing template (protects unique fast/soft/emphasized/noisy variants, RGS §17). Evict the lowest-utility template; if the incoming template is itself redundant (nearest-neighbor DTW < ε) and lower utility than all kept, discard it instead. Never let one role collapse the set. Distance→confidence: `conf = exp(−γ·distance)`.

### 10.5 Persistence coalescing (HLD §17, RGS §20)
Coalesce by `coalesce_key`, keep latest, for state ops (UPDATE_TOKEN_MASTERY, UPDATE_CHILD_STATE, UPSERT_CONFUSION, UPSERT_ACOUSTIC_TEMPLATE). NEVER coalesce INSERT_CORRECTION_LOG / INSERT_SESSION_HISTORY (event history must persist each row).

### 10.6 Correction parsing (HLD §14, RGS §8/§24)
Layer 1 cue keywords {no, wrong, incorrect, "correct to"}; Layer 2 validate intent + extract corrected token + detect contradiction. Debounce within 500–1000 ms window; forward only final stable CorrectionDTO.

---

## 11. Interrupt Architecture (Rule 38, HLD §18)

- `InterruptChannel` = `threading.Event` (`interrupt_event`) + 1-slot latest-wins `InterruptSignalDTO` holder. **Separate from the Event Queue** (Rule 38).
- T7 listener: on ESC → `interrupt_event.set()` + store signal. Tiny, no other work.
- Interruptible operations poll `interrupt_event` at fine granularity: TTS playback between ~50 ms blocks; response generation / reasoning between steps. Guaranteed reaction ≤200 ms (Rule 38).
- `critical_pending` (separate `threading.Event`) is polled between playback blocks so T1 aborts speech and drains the event promptly (Rule L10). It is a wake flag only — not user interrupt, not a 4th queue. **Ownership (Rule L13):** only T3 sets it; only T1 clears it, and only after the corresponding CRITICAL EventDTO is consumed and the recovery transition completes (prevents a stuck flag aborting future playback).
- Interrupt CAN stop: TTS, response generation, reasoning. Interrupt CANNOT kill: an in-flight DB commit or an atomic state swap (HLD §18). After interrupt: SPEAKING/THINKING → LISTENING; `interrupt_event.clear()` on the boundary.

### 11.1 Memory-Pressure Degradation (Rule L11 — NFR ≤4 GB, RGS §23)
T3 (or a lightweight HealthMonitor) samples process RSS via an infrastructure probe (e.g. `psutil`, behind an interface — Rule T9):
- **≥80% of 4 GB (warning):** shrink optional caches; **drop SOFT events earlier** (queues are NOT resized — Rule L15); emit METRICS.
- **≥90% (critical):** set health=DEGRADED (`PERSISTENCE_DEGRADED`/memory reason); drop SOFT events, pause acoustic-template growth (defer UPSERT_ACOUSTIC_TEMPLATE), disable optional caches.
Recovery below thresholds restores HEALTHY. Reuses HealthState/FailureReason (Rule 60) — no new session states.

---

## 12. Session State Machine (core/domain/transitions — RGS §25, HLD §11)

Legal transitions (everything else is illegal → rejected + logged; tested per TS §4):
```
BOOTING            → LISTENING | RECONNECTING
LISTENING          → THINKING (signal≠NOISE) | LISTENING (NOISE) | RECONNECTING
THINKING           → SPEAKING | LISTENING (interrupt) | RECONNECTING
SPEAKING           → AWAITING_CORRECTION (EVALUATABLE, Rule 64) | LISTENING (NON_EVALUATABLE | interrupt)
AWAITING_CORRECTION→ THINKING (valid correction | normal input — Rule L9 lazy eval) | LISTENING (interrupt)
RECONNECTING       → LISTENING (recovered) | RECONNECTING (retry)   ; health=FAILED on exhausted retries
ANY                → RECONNECTING (device failure)
```
Health (orthogonal, Rule 60): `HEALTHY ↔ DEGRADED ↔ FAILED` with `failure_reason`. Health never appears in the session transition table — prevents state explosion (Rule 60).

---

## 13. Sequence Flows (HLD §21, TS §6)

**1. Normal lesson (EVALUATABLE):**
LISTENING → [T2 frames → Audio Queue] → T1 Perception finalizes VALID_SPEECH → THINKING → ChildBrain REPEAT_TOKEN → ResponseEngine (EVALUATABLE) → suspend_input → SPEAKING (play) → clear_buffers → resume_input → AWAITING_CORRECTION.

**2. Correction loop:** Teacher "A" → Baby "E" (wrong) → AWAITING_CORRECTION → teacher "no, A" → CorrectionParser → VALID CorrectionDTO → SessionManager emits CORRECTION_VALIDATED (Event Queue) → T4 LearningEngine EMA update → PersistenceIntentDTO → T5 DBWriter persists → Baby acknowledges.

**3. Ambiguous speech:** fusion 0.15–0.50 → SignalType AMBIGUOUS_SPEECH → THINKING → ASK_REPEAT ("Again?") → SPEAKING → LISTENING (NON_EVALUATABLE).

**4. Mic disconnect/reconnect:** PortAudioError → T3 emits DEVICE_FAILURE → SessionManager → RECONNECTING + health DEGRADED → backoff 2/4/8/16 s → recovered → LISTENING + health HEALTHY; else health FAILED (DEVICE_RECOVERY_FAILED).

**5. Interrupt:** ESC → T7 sets interrupt_event → T1 playback loop detects within ≤200 ms → AudioEngine.stop → SPEAKING→LISTENING; DB commits in flight on T5 unaffected.

**6. DB retry:** write "database locked" → busy_timeout (3 s) → app retry → pending retry slot; coalescible state intents merged; corrections_log rows never dropped (HLD §17). Sustained failure → health DEGRADED (PERSISTENCE_DEGRADED).

**7. Shutdown:** SHUTDOWN event → stop input (T2) → stop accepting new utterances → flush Event Queue (T4) → flush Persistence Queue (T5) → finalize session_history → close writer connection → join T2/T3/T4/T5/T7. Atomic commits allowed to finish (HLD §18).

---

## 14. Failure Semantics (per module — TS §12/§13, RGS §24)

| Module | Recoverable | Degraded | Terminal |
|--------|-------------|----------|----------|
| AudioEngine | buffer overrun → drop oldest | repeated underruns | device gone → DEVICE_RECOVERY_FAILED |
| Perception | low confidence → AMBIGUOUS/NOISE | STT slow | STT_UNAVAILABLE → health DEGRADED |
| LearningEngine | transient calc skip | event backlog | — (never crashes hot path) |
| DBWriter | busy_timeout retry | pending-retry backlog | disk full → PERSISTENCE_DEGRADED |
| Supervisor | reconnect backoff | partial recovery | retries exhausted → FAILED |

All failures isolated; local failure must not cascade (HLD §20). Severity coverage (recoverable/degraded/terminal) is mandated by Rule T13.

---

## 15. Startup / Shutdown Sequencing (app/bootstrap.py)

**Startup (ordered):** load config → open IDatabase (run migrations) → construct repositories → start T5 DBWriter → start T4 LearningEngine → construct core modules (DI via container) → start T3 Supervisor → start T7 interrupt listener → start T2 audio (IAudioInput) → SessionManager BOOTING → LISTENING (or RECONNECTING on device fail).
**Shutdown:** see Sequence Flow 7. `main.py` only calls `bootstrap.start()` / `bootstrap.stop()` — no business logic (Rule 26).
**Shutdown SLA (Rule L12):** graceful budget ≤5 s. On expiry: force-stop input, stop accepting new work, flush only critical/in-flight writes. The forced path MUST let an already-started atomic commit finish — it never kills a commit mid-flight (HLD §18). Any unflushed coalescible state is recoverable next boot (crash-recovery ≤5 min loss, RGS §23).

---

## 16. Test Hooks Designed-In (TS compliance)

- **IClock** everywhere → no wall-clock sleeps (Rule T10/T12); FakeClock in unit tests.
- All engines behind interfaces → fully mockable Fast Mocked Suite (TS §8 Env1).
- Fault-injection hooks (test-mode only, Rule T11): audio disconnect, DB lock, queue saturation, interrupt timing, garbage STT — injected at adapter boundaries.
- Pure `core/domain` (mastery/forgetting/fusion/transitions) → deterministic unit tests <5 s (TS §4).
- Architecture-preserving invariants are asserted (bounded queues, single writer, hot-path non-blocking, duplex isolation, adapter boundaries) per merge Gate 4 (Rule T20/T23).

---

## 17. Rule Compliance Matrix (spot-check)

| Rule | Where satisfied |
|------|-----------------|
| 3 bounded queues + policies (RGS §19–20) | §4 |
| Single writer / semantic intents (Rule 53/59) | §3 T5, §6 PersistenceIntentDTO, §8.9 |
| Interrupt ≤200 ms dedicated channel (Rule 38) | §3 T7, §11 |
| Duplex isolation (Rule 35) | §8.2, §13 flow 1 |
| IClock / interfaces only (Rule T9/T10) | §7, §10, §16 |
| LearningEngine no language parse (Rule 61) | §8.6, §8.7 |
| Health ≠ session state (Rule 60) | §5, §12 |
| Acoustic N=5, no raw audio (RGS §17, Rule 30) | §9, §10.4 |
| No logic in main.py / DB via repos (Rule 26) | §2, §8.9, §15 |
| Reversible learning (RGS §26) | §8.6 |

---

## 18. Open Items Carried Forward
- **Phase-1 engine choices FROZEN (2026-06-25, user directive to proceed without gating on L5):**
  STT = faster-whisper (tiny, int8); TTS = pyttsx3 (offline SAPI, zero download; Piper as a warmer-voice upgrade later); Acoustic = MFCC+DTW (`MfccDtwMatcher`, wiring deferred — PerceptionEngine runs STT-only until templates exist); Audio I/O = sounddevice/PortAudio. L5 benchmark harness remains available for later tuning, not a blocker.
- Doc discrepancy from specs: RGS §29 sequence diagrams "Pending" vs HLD §24 "Completed" — does not block LLD; flag before implementation.
- Exact queue capacities + decay constants (λ_t, λ_i, γ, ε) to be tuned on target hardware.

## 19. Completion Status — FINAL FREEZE (v1.2)
LLD v1.2 covers: repo structure, thread model, queue specs, enums, DTOs, interface contracts, module designs, DB schema, algorithms, interrupt architecture, memory-pressure degradation, state machine, sequence flows, failure semantics, startup/shutdown, test hooks, compliance matrix.
- v1.1 resolved all 9 strict-review issues (6 adopted, 2 partial, 1 rejected-with-reason; rules L8–L12).
- v1.2 merged precision patches L13–L15 (critical_pending ownership, hard CRITICAL reservation, immutable queue capacities).

**Status: CANONICAL FINAL FREEZE — fully approved. Rule L7 gate is OPEN; implementation scaffold permitted.**
Project pipeline: Requirement Gathering ✅ · HLD ✅ · Test Strategy ✅ · Low-Level Design ✅.
