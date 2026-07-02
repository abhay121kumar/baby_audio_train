# Baby AI — Locked Context Memory

> E-drive memory anchor (Rule 4: context lives in CLAUDE.md + docs/, never C:).
> Source of truth = the two frozen specs below. This file is a condensed, faithful index — read the originals before any design/code decision.
> Sources:
> - doc/baby_ai_requirement_gathering_v1_1.md (RGS v1.1, canonical frozen)
> - doc/baby_ai_high_level_system_design_v1.md (HLD v1.0, complete)
> - doc/baby_ai_test_strategy_v1.md (TS v1.0, complete & frozen)

---

## LLD decisions frozen (2026-06-25, user-approved)
- **Rule L1 — Concurrency:** thread-based + bounded `queue.Queue`; single dedicated DBWriter thread; orchestration on main thread; NO asyncio in core v1. Structured thread ownership (Main/SessionManager, PortAudio callback, Audio Supervisor, LearningEngine, DBWriter, Interrupt listener; optional TTS worker).
- **Rule L2/L4 — Acoustic:** Phase-1 MFCC(13–20 + delta) + DTW behind `IAcousticMatcher`; Phase-2 embedding matcher via same interface. Templates stored generically (vector_blob) — no model in v1.
- **Rule L3 — Feature versioning:** every acoustic template stores `feature_type` + `feature_version` (e.g. mfcc/1) to avoid migration chaos.
- **Rule L5 — Engine selection benchmark-driven:** concrete STT/TTS chosen only after on-hardware benchmark (STT cold<2s, short-utt<300ms; TTS first-audio<150–250ms, interrupt-stop≤200ms). Not frozen in LLD.
- **Rule L6 — Engine-agnostic adapters:** LLD fully defines ISTT/ITTS/IAudioInput/IAudioOutput; concrete engines deferred (Rule T9/DIP).
- **Rule L7 — Deliverable:** one canonical design-only LLD doc (implementation-ready textual signatures, no production code) — doc/baby_ai_low_level_design_v1.md. No code until LLD review complete.
- **Rule L8 — Event Queue critical overflow non-blocking:** producer emit never blocks T1; reserve CRITICAL capacity (64/256), evict SOFT, coalesce duplicate CRITICAL, else health=DEGRADED+log.
- **Rule L9 — Lazy correction window:** AWAITING_CORRECTION is event-driven (no timer thread); elapsed evaluated on next event. The 500–1000ms is CorrectionParser debounce for one utterance, NOT a state timeout.
- **Rule L10 — Optional TTS worker:** playback stays on T1 (chunked, checks interrupt + critical_pending); add dedicated T6 only if benchmarked engine blocks past a chunk.
- **Rule L11 — Memory-pressure degradation:** RSS vs 4GB ceiling — ≥80% shrink caches/queue headroom; ≥90% health=DEGRADED safe-mode (drop SOFT, pause template growth).
- **Rule L12 — Shutdown SLA ≤5s:** force after budget but never kill an in-flight commit (HLD §18).
- **Rule L13 — critical_pending ownership:** only T3 sets, only T1 clears (after CRITICAL event consumed + recovery transition). Prevents stuck-flag race.
- **Rule L14 — Hard CRITICAL reservation:** PriorityEventQueue enforces soft≤192 ∧ critical≤64 ∧ total≤256; SOFT rejected when soft region full even if total<256 (makes L8 real).
- **Rule L15 — Queue capacities immutable at runtime:** fixed after bootstrap; memory mitigation only drops SOFT/pauses growth/disables caches, never resizes queues.
- **Rule I1 — No vendor/hardware imports in core/ or modules/:** only infrastructure/ + app/container.py may import sounddevice/whisper/sqlite3/pyttsx3/piper/psutil/numpy/OS APIs. Enforced by tests/unit/test_architecture_boundaries.py.
- **LLD review verdict (2026-06-25):** strict-review round 1 → 9 issues (6 adopted, 2 partial, 1 REJECTED-with-reason: Issue 3 "drop T4 thread" violates HLD §4/§6.6/§15 cold-lane isolation = Inviolable Rule). Round 2 → reviewer accepted the rejection + approved; added precision patches L13–L15. **LLD v1.2 = CANONICAL FINAL FREEZE, approved. Rule L7 gate OPEN — implementation scaffold permitted.**
- **Rule I2 — Persist enum .value not .name** (StrEnum; repos coerce via _ev). **Rule I3 — internal import-graph direction enforced** (app→all, modules/infra/storage→core+config, core→config; enforced in test_architecture_boundaries.py).
- **Rules I4–I7 frozen:** I4 centralized SQLite retry classifier; I5 DBWriter bounded batch (128); I6 bounded pending-retry merge (coalescible last-wins, history appended, cap 1024); I7 SessionManager side-effect thin (coordinate only).
- **I2 implemented as lowercase wire tokens:** enum .value decoupled from member names (e.g. ErrorSeverity.MODERATE.value=="moderate"); values are the frozen DB/wire contract.
- **Rules I8–I11 frozen:** I8 exception-safe duplex (try/finally resume); I9 active-speech ownership (set/clear in finally); I10 AWAITING routing precedence (cue > new-lesson > bare-token; via PerceptionDTO.is_new_lesson_intent); I11 LearningEngine atomic per event (compute-all-then-emit, failed_events counter).
- **Rules I12–I14 frozen:** I12 confusion directional (predicted,correct) never mirrored; I13 LearningEngine dedup by event_id (bounded LRU 256, failed not remembered); I14 metrics() → LearningMetricsDTO observable.
- **Rules I15–I18 frozen:** I15 canonical normalize_token (core/domain/tokens); I16 negation scope local ("not A B"→INCOMPLETE); I17 severity MINOR/MODERATE/SEVERE (cue count + emphatic); I18 ChildBrain policy-only/read-only (no DB/writes, enforced by import-graph test).
- **Rules I19–I22 frozen:** I19 confusion hysteresis (enter≥0.50/exit<0.40); I20 epsilon mastery bands (confident≥0.85>curious≥0.40>trying); I21 memory-aware greet (GREET_WITH_MEMORY if last_practiced_token); I22 ResponseEngine formats-not-policy.
- **Rules I23–I26 frozen:** I23 deterministic template selection (injected RNG); I24 fixed tts_meta {emotion,interruptible,priority,speech_rate}; I25 verbosity guard (≤12 normal / ≤20 greet); I26 AudioSupervisor owns retry schedule exclusively.
- **Rules I27–I28 frozen:** I27 optional retry jitter (default off, AudioSupervisor-applied); I28 supervisor metrics() snapshot. Plus: L5 phase MUST use E-drive venv + redirected caches (Rule 1).
- **Project pipeline:** RG ✅ · HLD ✅ · TS ✅ · LLD ✅ (v1.2 frozen) · Impl 1–3 ✅ · 4A–4G ✅ (ALL engine-free modules) · **L5 harness ✅ built, NOT run** (scripts/bench + doc/baby_ai_l5_benchmark_plan_v1.md). **144 tests pass ~0.6s.**
- **SYSTEM CODE-COMPLETE (2026-06-25):** PerceptionEngine, full app/container wiring, app/bootstrap (threads), app/main entrypoint, concrete adapters (audio_io/stt/tts/acoustic), audio_engine (MicPerceptionSource+ConcreteSpeaker). Engines frozen (no benchmark gating, user directive): faster-whisper(tiny)/pyttsx3/MFCC+DTW(deferred)/sounddevice. **END-TO-END proven** (test_end_to_end runs whole brain, audio faked). **152 tests ~0.3s.**
- **LAUNCH-READY & VERIFIED:** engines installed in E:\...\.venv (caches→E:); whisper-tiny cached on E:; live boot confirmed (mic→6 threads→LISTENING/HEALTHY→clean stop); Intel mic + Realtek speakers present. Launch via `scripts/run_baby.ps1`. State DB E:\...\baby_state.db.
- **ONLY remaining user step = teaching** (talk to mic). "Training" = the teaching loop (EMA+corrections in SQLite); NO neural training in V1 (RGS §28). Backlog (non-blocking): acoustic-template wiring, ESC interrupt thread, Piper upgrade, integration/e2e/chaos expansion.
- **Tooling:** Python 3.13.7; pytest; run `python -m pytest -q` from project root (pyproject sets pythonpath=["."]).

## 0. Operating rules locked for this project (from CLAUDE.md)
1. **Everything on E-drive — never C:.** Claude's own storage (transcripts, memory, task outputs) must be migrated off C: via the migration script (mirrors .claude to E:, sets CLAUDE_CONFIG_DIR / TMP / TEMP to E:, keeps C: as reversible backup).
   - STATUS (this session): NOT applied — CLAUDE_CONFIG_DIR empty, TMP/TEMP still C:. Flagged to user.
3. **NEVER use the Workflow tool** (it spills subagent transcripts/scripts to C:). All multi-step work done inline.
4. **Session/context notes → CLAUDE.md + docs/ on E:, never C:.**
5. Process rules:
   - **TO RUN block**: any reply that changes code/config (or asks the user to act) ends with a copy-paste-ready TO RUN block.
   - **RCA discipline**: read full primary source before any root-cause claim; quote raw lines, never guess.
   - **The Inviolable Rule**: never remove or weaken a fail-safe layer.

---

## 1. What Baby AI is
A continual-learning **digital child** that learns from a single teacher via natural voice interaction. Warm, patient, curious, emotionally alive. Metaphor: child learning from parent/teacher.
NOT a voice assistant (not Siri/Alexa), no task automation, no OS/browser control.

Core loop: Teacher Input → Listen → Understand → Respond → Get Corrected → Learn → Improve.

Learning progression (tokens progress independently — no "stage prison", Rule 5):
phonemes/alphabets → syllables → words → simple sentences → conversation → reasoning/memory recall.

## 2. Modules (6 core)
1. **SessionManager** — orchestrator ("brainstem"): lifecycle, state transitions, routing, interrupt handling, event coordination. Owns session state + health state + interaction context. Does NOT own speech/learning/DB.
2. **AudioEngine** — hardware-facing: mic capture, **light VAD only**, TTS/speaker, mute/unmute, buffer cleanup. No business/DB/orchestration logic.
3. **PerceptionEngine** — speech intelligence: deep segmentation, utterance finalization, STT, acoustic matching, confidence scoring, signal classification, correction detection. Outputs structured DTO.
4. **ChildBrain** — RAM-only runtime cognition: lesson understanding, reasoning, decision, response-intent. No long-term memory (that's DB).
5. **ResponseEngine** — output: response text + metadata + type classification → ResponseDTO.
6. **LearningEngine** — cold-lane only: EMA mastery, decay/forgetting, confusion updates, acoustic templates, bias vectors. Never blocks interaction. **Never parses raw language** (Rule 61).

Supporting services: **DBWriter**, **Audio Supervisor**, **Correction Parser**, **Queue Manager**.

## 3. Two execution lanes
- **Hot path (sync, ≤500ms reflex):** Audio → Perception → ChildBrain → Response → Audio.
- **Cold path (async, eventually consistent):** Events → Learning → Persistence → Database.

## 4. Queues (exactly 3, all bounded)
1. **Audio Queue** — producer AudioEngine, consumer PerceptionEngine. Overflow: drop oldest (fresh > stale).
2. **Event Queue** — producer SessionManager/Supervisor, consumer LearningEngine/handlers. Priority-aware. Critical: interrupt, correction validated, device failure. Soft: metrics, checkpoint.
3. **Persistence Queue** — producer LearningEngine, consumer DBWriter. Batch + coalesce. **Stores semantic write intents, not raw SQL** (Rule 53), e.g. `{version,op:"UPDATE_TOKEN_MASTERY",payload:{token,value}}`.

## 5. State model (two layers)
- **Session states** (owned by SessionManager): BOOTING, LISTENING, THINKING, SPEAKING, RECONNECTING, AWAITING_CORRECTION.
- **Health states** (Rule 60 — alarms are health, not session states): HEALTHY, DEGRADED, FAILED. Failure reasons e.g. DEVICE_RECOVERY_FAILED, PERSISTENCE_DEGRADED. Prevents state explosion.
- Rule 64: after SPEAKING, if response EVALUATABLE → AWAITING_CORRECTION; else → LISTENING.

## 6. Perception & confidence
- Signal types (Rule 58, DTO field `signal_type`; SessionManager consumes this, not raw thresholds): NOISE (<0.15, ignore silently), AMBIGUOUS_SPEECH (0.15–0.50, ask repeat), VALID_SPEECH (>0.50).
- Two understanding modes: Short-utterance fusion (STT + acoustic matcher + fusion) for phonemes/alphabets/syllables; Long-utterance (STT + intent classification + semantic) for sentences/reasoning.
- VAD hybrid: light VAD in AudioEngine (energy + min-duration gate); deep segmentation in PerceptionEngine.

## 7. Correction & learning
- Correction detection hybrid: Layer 1 fast cue ("no","wrong","incorrect"); Layer 2 intent validation → CORRECTION | NORMAL_INPUT. In AWAITING_CORRECTION, correction bias increases.
- **Correction Parser** extracts corrected token / detects contradictions. LearningEngine consumes only structured correction DTOs (Rule 61), e.g. `{intent:"CORRECTION",correct_token:"A",confidence:0.95}`.
- Learn only from validated corrections (Rule 2); teacher is authority (Rule 1 teaching). Text fallback allowed (Rule 4 teaching).
- Adaptive learning weight 0.1 ≤ w ≤ 0.5, depends on prediction confidence, correction quality, error severity.
- Correction window 500–1000ms; only final stable correction persists.

## 8. Mastery & forgetting
- Per-token mastery, EMA: `M_new = αX + (1−α)M_old`, X=1 success/0 failure, α adaptive (recent matters more).
- Hybrid forgetting: time decay (slow for unused) + interference decay (similar sounds, e.g. A↔E, E↔I).
- Rule 22: forgetting slower than learning; learning ≈ 5–10× forgetting speed. Learning updates reversible.

## 9. Persistence (SQLite)
- Single-writer (Rule 59): exactly one writable connection owned by DBWriter; all writes serialized via Persistence Queue; read-only connections allowed.
- Mode WAL; busy_timeout=3000; synchronous=NORMAL; foreign_keys=ON.
- Tables: child_state, token_mastery, corrections_log, session_history, acoustic_memory.
- DB lock recovery: SQLite busy timeout → app-level retry → pending retry slot. Coalescing allowed for state updates, NOT for event history.

## 10. Acoustic memory & storage
- Bounded distilled templates per token, N≈5 (normal/fast/emphasized/soft/recent-best). Replace weakest / discard redundant.
- Rule 30: never store raw audio long-term (raw audio temporary only); persist embeddings/distilled features only.

## 11. Audio safety & interrupts
- Rule 35 Hard Duplex Isolation: mic & speaker never active simultaneously. Flow: suspend_input() → playback → clear_buffers() → resume_input().
- States during audio: LISTENING / THINKING / SPEAKING.
- V1: no voice interruption. Manual interrupt: ESC (later stop button). Rule 38: interrupt completes ≤200ms via dedicated priority channel (not normal event queue). Interrupt can stop TTS/response-gen/reasoning; CANNOT kill DB commit or atomic state swap.

## 12. NFR
- Latency: reflex ≤500ms; conversation 500–1500ms; reasoning 1.5–3s.
- Uptime 4–12h. Hardware: Windows, CPU-only, 16GB RAM, SSD. RAM ≤4GB. Storage ≤5GB. Crash recovery ≤5min loss.

## 13. Architecture laws (frozen)
- Modules communicate only via DTOs/queues/contracts. No cross-module state mutation; no shared mutable memory.
- No business logic in main.py. DB access only via repositories. Bounded queues only; one DB writer; no raw audio archival.
- Hot path lightweight; heavy work off hot path; no blocking DB calls in hot path; callback thread minimal; interrupts highest priority.
- SOLID mandatory (SRP, OCP, DIP). Repo layout (feature-based): app/ core/ modules/ infrastructure/ storage/ tests/ scripts/ config/.

## 14. Implementation strategy
- Phase 1: Audio → Perception → rule-based ChildBrain → TTS. No heavy LLM (curriculum is mostly sounds/alphabets/syllables).
- Phase 2: add LLM for long conversation, reasoning, advanced memory dialogue. Architecture allows replacing STT/TTS/LLM without redesign.
- V1 non-goals: full duplex, wake word, tool calling, browser automation, GPU training, hot-loop LoRA, heavy 7B+ local LLM, raw audio archival.

## 15. Status
- Done: requirements, FR, NFR, failure handling, HLD (modules/data flow/concurrency/state/failure/persistence/recovery/sequence diagrams), repo structure, **Test Strategy (TS v1.0 frozen)**.
- Pending: Low-Level Design. (RGS also lists sequence diagrams pending; HLD marks them done — note the discrepancy when picking next task.)

## 16. Test Strategy (TS v1.0)
- **Risk tiers (T1):** Tier 1 zero-tolerance (SessionManager, Queues, DBWriter, LearningEngine, Interrupt Channel, Retry Logic) 90–100% behavior; Tier 2 (Perception, CorrectionParser, Audio Supervisor, Acoustic Template Mgr) 70–85%; Tier 3 (CLI/logs/banners) regression-only.
- **Pyramid (T2/T3):** Unit 45% / Integration 35% / E2E+Chaos 20% — engineering emphasis, not raw count.
- **Unit:** deterministic, no threads/hardware/real DB, full suite <5s. Domains: LearningEngine math (EMA, dyn weight, decay, confusion, bias), session state machine (legal/illegal transitions), CorrectionParser (valid + false positives), perception classification (NOISE/AMBIGUOUS/VALID), queue policies (drop-oldest, coalescing, interrupt priority).
- **Integration (<2–5min):** audio queue producer/consumer + overflow; SessionManager+Perception routing; learning+persistence correction pipeline; DBWriter+SQLite (WAL, retries, pending retry slot, coalescing); interrupt+SessionManager (THINKING/SPEAKING/AWAITING_CORRECTION).
- **E2E:** normal lesson; correction loop (A→E→correction→mastery update); ambiguous → "Again?".
- **Chaos:** mic disconnect, DB lock storm, queue saturation, interrupt-during-TTS. **Critical SLA: interrupt ≤200ms.**
- **Environments (T4):** Env1 fast mocked (audio/TTS/STT/failures mocked; unit <5s, integ <5min); Env2 hardware sanity (real mic/speaker/PortAudio; device init, VAD, TTS, interrupt, supervisor recovery).
- **Cadence (T5):** fast (save/commit → unit+critical integ); smoke (pre-merge → full mocked + hardware sanity); soak (nightly/weekly → 4–12h stability).
- **Fixtures (T6–T8):** synthetic (silence/noise/burst) + real WAVs under `tests/fixtures/audio/{clean,noisy,edge}/`; WAV metadata required: token, duration, noise level, expected signal type.
- **Dependency rules (T9/T10):** core depends only on interfaces — IAudioInput, IAudioOutput, ISTT, ITTS, IDatabase, IClock; never directly on sounddevice/whisper/sqlite/OS APIs. Time injectable via IClock; never hardcode time.time().
- **Fault injection (T11–T13):** test-mode only — audio disconnect, DB lock, queue saturation, interrupt timing, garbage STT; injectable clock not wall-clock sleeps; cover recoverable/degraded/terminal severities.
- **Coverage (T14–T16):** primary = behavior, secondary = line. Tier1 behavior 95–100% / line 85–95%; Tier2 behavior 80–90% / line 70–85%; Tier3 regression-only. Compound scenarios (DB lock+interrupt, saturation+reconnect, ambiguous+correction). Dashboard tracks line + scenario + chaos coverage.
- **Regression (T17–T19):** reproduce → failing test → fix → green → keep forever; test root invariant; every escaped bug updates scenario/chaos/invariant suite.
- **Release gates (T20–T23):** merge needs relevant verification + no critical regression + coverage unchanged/improved (regressions justified) + **architecture preserved** (bounded queues, single DB writer, non-blocking hot path, duplex isolation, adapter boundaries) + static checks (lint/format/types/import-cycles). HLD violations block merge.
- **Merge vs release (T24):** merge = daily integration; release = full + hardware + chaos + soak suites; soak is release-level only.
- **Definition of Done:** requirement implemented, state transitions correct, failure paths handled, tests pass, regression-safe, no HLD violation, adequate observability.
