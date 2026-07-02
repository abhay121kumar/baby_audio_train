
# Baby AI — High-Level System Design (HLD v1.0)

## 1. Purpose

This document defines the **complete High-Level System Design (HLD)** for Baby AI.

Goal:
Transform requirement specification into an architecture blueprint that is:
- simple
- robust
- scalable
- easy to understand
- SOLID compliant
- producer-consumer safe

This HLD intentionally stays above implementation details.
It defines:
- modules
- responsibilities
- boundaries
- communication contracts
- state model
- concurrency model
- persistence architecture
- failure recovery architecture
- runtime orchestration

LLD (class design) is intentionally excluded.

---

# 2. System Philosophy

Baby AI is not a voice assistant.

It is a **continual learning digital child**.

Core loop:

Teacher Input
→ Listen
→ Understand
→ Respond
→ Get Corrected
→ Learn
→ Improve

The system must feel like:
- a child
- emotionally alive
- continuously learning

System constraints:
- CPU-only laptop target
- low RAM
- local-first
- long uptime
- deterministic behavior

---

# 3. Architectural Goals

Primary goals:

1. Low latency reflex responses
2. Deterministic state transitions
3. Strong failure isolation
4. Bounded memory usage
5. Easy module replacement
6. Future scalability

Architecture laws:

- No hidden state mutation
- No cross-module state access
- All communication via contracts
- Hot path must remain lightweight
- Heavy work stays off hot path

---

# 4. Macro Architecture

System split into two execution lanes.

## Hot Path (Synchronous)

Handles real-time interaction.

Pipeline:

Audio
→ Perception
→ ChildBrain
→ Response
→ Audio

Properties:
- deterministic
- latency sensitive
- synchronous
- user-facing

Target latency:
≤ 500 ms for reflex flow

---

## Cold Path (Asynchronous)

Handles learning and persistence.

Pipeline:

Events
→ Learning
→ Persistence
→ Database

Properties:
- non-blocking
- background
- fault tolerant
- eventually consistent

---

# 5. Module Architecture

Core modules:

1. SessionManager
2. AudioEngine
3. PerceptionEngine
4. ChildBrain
5. ResponseEngine
6. LearningEngine

Supporting services:
- DBWriter
- Audio Supervisor
- Correction Parser
- Queue Manager

---

# 6. Module Details

## 6.1 SessionManager

Central orchestrator.

Responsibilities:
- lifecycle management
- state transitions
- routing
- interrupt handling
- event coordination

SessionManager owns:
- session state
- health state
- active interaction context

Does NOT own:
- speech processing
- learning logic
- database logic

It is the brainstem.

---

## 6.2 AudioEngine

Hardware-facing module.

Responsibilities:
- microphone capture
- light VAD
- speaker output
- TTS playback
- mute/unmute
- buffer cleanup

Rules:
- no business logic
- no DB logic
- no state orchestration

Important:
AudioEngine performs only light VAD.

---

## 6.3 PerceptionEngine

Speech intelligence module.

Responsibilities:
- deep segmentation
- utterance finalization
- STT
- acoustic matching
- confidence scoring
- signal classification
- correction detection

Input:
speech chunks

Output:
structured DTO

---

## 6.4 ChildBrain

Runtime cognitive layer.

Responsibilities:
- lesson understanding
- contextual reasoning
- decision making
- response intent generation

Contains only RAM state.

Examples:
- current lesson
- weak tokens
- recent mistakes
- emotional context

Long-term memory stays in database.

---

## 6.5 ResponseEngine

Output generation module.

Responsibilities:
- response text generation
- response metadata generation
- response type classification

Response types:
- EVALUATABLE
- NON_EVALUATABLE

Output:
ResponseDTO

---

## 6.6 LearningEngine

Background learning module.

Responsibilities:
- mastery updates
- EMA calculations
- forgetting
- confusion updates
- acoustic template updates
- bias vector updates

Cold lane only.

Never blocks user interaction.

---

# 7. Supporting Components

## 7.1 DBWriter

Single database writer.

Responsibilities:
- consume persistence queue
- serialize writes
- retry failed writes
- coalesce updates

Exactly one writable SQLite connection.

---

## 7.2 Audio Supervisor

Background lifecycle manager.

Responsibilities:
- monitor audio health
- reconnect microphone
- emit device events

Never runs inside audio callback.

---

## 7.3 Correction Parser

Dedicated correction parsing layer.

Responsibilities:
- parse correction phrases
- extract corrected token
- detect contradictions

Important:
LearningEngine never parses language.

---

# 8. Communication Model

Modules communicate only via:
- DTOs
- queues
- contracts

Forbidden:
- direct state mutation
- shared mutable memory across modules

Communication styles:

## Sync Calls
Hot path only.

Example:
SessionManager → ChildBrain

## Async Events
Cold path only.

Example:
SessionManager ~> LearningEngine

---

# 9. Queue Architecture

Exactly 3 queues.

---

## Audio Queue

Producer:
AudioEngine

Consumer:
PerceptionEngine

Payload:
speech chunks

Overflow:
drop oldest

Reason:
fresh audio > stale audio

---

## Event Queue

Producer:
SessionManager / Supervisor

Consumer:
LearningEngine / system handlers

Payload:
events

Priority-aware.

Critical events:
- interrupt
- correction validated
- device failure

Soft events:
- metrics
- checkpoint

---

## Persistence Queue

Producer:
LearningEngine

Consumer:
DBWriter

Payload:
semantic persistence intents

Supports:
- batching
- coalescing

---

# 10. VAD Architecture

Hybrid VAD model.

---

## Light VAD (AudioEngine)

Purpose:
Reject silence early.

Uses:
- energy gate
- minimum duration gate

Cheap.

---

## Deep Segmentation (PerceptionEngine)

Purpose:
Understand speech boundaries.

Performs:
- phoneme segmentation
- utterance completion
- confidence estimation

---

# 11. State Model

Two state layers.

---

## Session States

- BOOTING
- LISTENING
- THINKING
- SPEAKING
- RECONNECTING
- AWAITING_CORRECTION

Owned by SessionManager.

---

## Health States

- HEALTHY
- DEGRADED
- FAILED

Failure examples:
- DEVICE_RECOVERY_FAILED
- PERSISTENCE_DEGRADED

This prevents state explosion.

---

# 12. Interaction Model

Normal interaction:

Teacher speaks
→ system listens
→ system understands
→ system responds

If evaluatable:
SPEAKING → AWAITING_CORRECTION

Else:
SPEAKING → LISTENING

This is Rule 64.

---

# 13. Response Classification

Every response must declare response type.

## EVALUATABLE
Examples:
- repeat alphabet
- pronunciation attempt
- token repetition

These expect correction.

---

## NON_EVALUATABLE
Examples:
- greetings
- emotional responses
- conversation

These do not expect correction.

---

# 14. Correction Architecture

Correction detection uses hybrid logic.

Layer 1:
Fast cue detection

Keywords:
- no
- wrong
- incorrect

Layer 2:
Intent validation

Output:
- CORRECTION
- NORMAL_INPUT

When in AWAITING_CORRECTION:
correction bias increases.

---

# 15. Learning Architecture

Learning triggered only by validated correction.

Pipeline:

Correction validated
→ event emitted
→ LearningEngine
→ update symbolic memory
→ update acoustic memory
→ persist

Learning is:
- event-driven
- async
- bounded

---

## Symbolic Memory

Stores:
- token mastery
- confusion map
- history

Uses EMA.

---

## Acoustic Memory

Stores:
distilled representative templates

Per token:
max ~5 templates

No raw audio archival.

---

# 16. Persistence Architecture

Database:
SQLite

Mode:
WAL

Settings:
- busy_timeout=3000
- synchronous=NORMAL
- foreign_keys=ON

Single writer architecture.

Read-only connections allowed.

---

# 17. DB Failure Recovery

Write failure example:
database locked

Recovery:
1. SQLite busy timeout
2. app-level retry
3. pending retry slot

Failed writes remain coalescible.

Coalescing allowed for:
- state updates

Not allowed for:
- event history

---

# 18. Interrupt Architecture

Manual interrupt:
ESC key

Interrupt uses dedicated priority channel.

Not normal event queue.

Why:
Need sub-200ms reaction.

Interrupt can stop:
- TTS
- response generation
- reasoning

Interrupt cannot kill:
- DB commit
- atomic state swap

Interrupt model:
hybrid cancellation

---

# 19. Audio Safety

Rule:
Hard Duplex Isolation

Mic and speaker never active simultaneously.

During speaking:
mic muted

Flow:
suspend_input()
→ playback
→ clear_buffers()
→ resume_input()

Prevents feedback loop.

---

# 20. Failure Isolation

System designed to survive:

- mic disconnect
- queue overflow
- STT garbage
- DB lock
- interrupt
- correction ambiguity

Each failure isolated.

Goal:
local failure must not cascade.

---

# 21. Sequence Flow Summary

Validated flows:
1. normal lesson
2. correction flow
3. ambiguous speech
4. mic recovery
5. DB retry
6. interrupt flow

All major runtime sequences validated.

---

# 22. Scalability Strategy

Phase 1:
CPU-only
Rule-based brain
No heavy LLM

Phase 2:
Optional:
- local LLM
- GPU
- cloud inference

Architecture supports replacement of:
- STT
- TTS
- LLM
without redesign

---

# 23. Architectural Constraints

Mandatory rules:

- bounded queues only
- one DB writer
- no raw audio archival
- no business logic in main.py
- no module leakage
- no blocking DB calls in hot path
- callback thread must remain minimal
- interrupts are highest priority

---

# 24. HLD Completion Status

High-Level System Design is complete.

Completed:
- module design
- data flow
- concurrency model
- state model
- failure model
- persistence model
- recovery model
- sequence diagrams

Pending (outside HLD):
- Low-Level Design
- Test Strategy
