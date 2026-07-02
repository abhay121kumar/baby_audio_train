
# Baby AI — Requirement Gathering Specification (RGS v1.1)

> Canonical frozen requirement specification after patch review.
> Supersedes v1.0.

## Change Log (v1.0 → v1.1)
Added:
- Rule 58 — Perception DTO semantic signal type
- Rule 59 — Single-writer SQLite architecture
- Rule 60 — Failure alarms are health states, not session states
- Rule 61 — LearningEngine never parses raw language
Updated:
- Persistence Queue now explicitly stores semantic write intents (Rule 53 clarified)

---

## 1. Project Overview

### Vision
Build a living digital child that learns from a single teacher through natural interaction.

The AI should feel:
- warm
- patient
- curious
- emotionally alive

Core metaphor:
A child learning from a parent/teacher.

Learning progression:
1. Sounds / phonetics
2. Alphabets / symbols
3. Syllables
4. Words
5. Sentences
6. Reasoning / memory recall

---

## 2. Scope

### In Scope
- Voice-driven learning loop
- Teacher gives lessons
- Baby listens
- Baby repeats / responds
- Teacher corrects mistakes
- System improves over time
- Persistent long-term memory
- Human-like forgetting + revision

### Out of Scope (V1)
This is NOT:
- Siri
- Alexa
- task automation assistant
- browser / OS control agent

Examples not in scope:
- Open Chrome
- Set alarm
- Send email

Primary purpose:
Learn like a child, not execute tasks.

---

## 3. Interaction Model

Main loop:

Input voice → STT → Understanding → Child decision → Response → Teacher correction → Learning

Teacher:
- teaches
- praises
- corrects
- revises
- tests

Child:
- listens
- imitates
- asks for clarification
- improves through correction

---

## 4. Learning Stages

Stage 1 — Phonemes / Alphabets
Examples:
- A
- B
- C
- ae
- ah

Short utterances are difficult for standard STT.
Use:
- STT
- acoustic matching
- fusion verification

Stage 2 — Syllables
Examples:
- ba
- ka
- ma

Stage 3 — Word Formation
Examples:
- apple
- ball
- cat

Stage 4 — Simple Sentences

Stage 5 — Conversation

Stage 6 — Reasoning / Memory Recall

---

## 5. Teaching Rules

Rule 1 — Teacher is authority  
Teacher corrections override system assumptions.

Rule 2 — Learn only from validated corrections  
No self-learning from uncertain signals.

Rule 3 — Session continuity  
Baby remembers previous lessons.

Rule 4 — Text fallback allowed  
Voice-first, text fallback for difficult corrections.

Rule 5 — Learning progression is flexible  
Tokens progress independently.
No stage prison.

---

## 6. Mastery System

Per-token mastery tracked individually.

Examples:
- A
- B
- ae
- ba
- apple

EMA formula:

M_new = αX + (1−α)M_old

Where:
- X = success(1) / failure(0)
- α = adaptive learning weight

Recent performance matters more.

---

## 7. Personality

Child must feel:
- warm
- innocent
- child-like
- emotionally bonded

Example:
Hi teacher! Yesterday we practiced A.

---

## 8. Correction Handling

Correction signals:
- No
- Wrong
- Correct to...
- typed correction

Pipeline:
Wrong prediction → correction → validation → learning update

Adaptive aggression depends on:
1. Prediction confidence
2. Correction quality
3. Error severity

Learning weight:
0.1 <= w <= 0.5

Rule 61 — LearningEngine never parses raw language  
LearningEngine consumes only structured correction DTOs.

Raw correction parsing belongs to:
- PerceptionEngine
or
- dedicated CorrectionParser

Example DTO:

{
  "intent": "CORRECTION",
  "correct_token": "A",
  "confidence": 0.95
}

---

## 9. Forgetting Model

Hybrid forgetting.

Time decay:
Unused skills decay slowly.

Interference decay:
Similar sounds interfere.

Examples:
- A ↔ E
- E ↔ I

Rule 22:
Forgetting must be slower than learning.
Learning speed ≈ 5–10x forgetting speed.

---

## 10. Audio Constraints

Rule 35 — Hard Duplex Isolation

States:
- LISTENING
- THINKING
- SPEAKING

Mic and speaker never active simultaneously.

---

## 11. Interruption Policy

Voice interruption unsupported in V1.

Manual interrupt supported:
- ESC
- stop button later

Rule 38:
Interrupt must complete within ≤ 200 ms.

---

## 12. Input Understanding

Two modes.

Short Utterance Fusion:
- phonemes
- alphabets
- syllables

Pipeline:
STT + acoustic matcher + fusion

Long Utterance Processing:
- sentences
- reasoning

Pipeline:
STT + intent classification + semantic understanding

---

## 13. Confidence Zones

Zone 1 — Noise
confidence < 0.15

Action:
Ignore silently.

Zone 2 — Ambiguous Speech
0.15–0.50

Action:
Ask repeat.

Zone 3 — Valid Speech
confidence > 0.50

Rule 58 — Perception DTO exposes semantic signal type

Allowed values:
- NOISE
- AMBIGUOUS_SPEECH
- VALID_SPEECH

Example DTO:

{
  "raw_text": "A",
  "confidence": 0.42,
  "signal_type": "AMBIGUOUS_SPEECH"
}

SessionManager consumes signal_type, not raw threshold logic.

---

## 14. High-Level Architecture

Modules:
1. SessionManager
2. AudioEngine
3. PerceptionEngine
4. ChildBrain
5. ResponseEngine
6. LearningEngine

Hot path:
Audio → Perception → Brain → Response → Audio

Cold path:
Events → Learning → Persistence

---

## 15. Module Responsibilities

SessionManager:
orchestrator

AudioEngine:
- microphone
- VAD
- TTS
- reconnect

PerceptionEngine:
- STT
- acoustic matching
- confidence scoring
- intent classification

ChildBrain:
RAM-only runtime cognitive state

ResponseEngine:
text + speech output

LearningEngine:
- EMA updates
- decay
- acoustic updates
- summaries

---

## 16. Database Design

SQLite chosen because:
- local
- simple
- robust

Tables:
1. child_state
2. token_mastery
3. corrections_log
4. session_history
5. acoustic_memory

Rule 59 — SQLite single-writer architecture

- Exactly one writable connection
- Owned by DB Writer service/thread
- All writes serialized through Persistence Queue
- Read-only connections allowed when necessary

---

## 17. Acoustic Memory

Bounded distilled memory.

Never store infinite acoustic history.

Per token:
keep N representative templates.

Recommended:
N = 5

Template examples:
- normal
- fast
- emphasized
- soft
- recent best

Replacement:
- append
- replace weakest
- discard redundant

---

## 18. Storage Rules

Rule 30:
Never store raw audio long-term.

Raw audio only temporary.

Persist:
- embeddings
- distilled features

---

## 19. Producer-Consumer Queues

Exactly 3 queues.

Queue 1 — Audio Queue
Producer: microphone
Consumer: perception
Overflow: drop oldest

Queue 2 — Event Queue
Producer: SessionManager
Consumer: LearningEngine
Priority aware.

Critical events:
- correction validated
- token mastered
- manual interrupt

Soft events:
- metrics
- checkpoint

Queue 3 — Persistence Queue
Producer: LearningEngine
Consumer: DB Writer

Supports:
- batching
- coalescing

Rule 53 — Persistence queue stores semantic write intents, not raw SQL

Example payload:

{
  "version": 1,
  "op": "UPDATE_TOKEN_MASTERY",
  "payload": {
    "token": "A",
    "value": 0.74
  }
}

---

## 20. Queue Rules

All queues bounded.

No unbounded queues.

Audio queue:
drop oldest

Event queue:
priority aware

Persistence queue:
batch + coalesce

---

## 21. Repository Structure

Feature-based.

Root:
- app/
- core/
- modules/
- infrastructure/
- storage/
- tests/
- scripts/
- config/

---

## 22. SOLID

Single Responsibility  
Open Closed  
Dependency Inversion

Mandatory architectural constraints.

---

## 23. NFR

Latency:
- Reflex ≤ 500 ms
- Conversation 500–1500 ms
- Reasoning 1.5–3 sec

Uptime:
4–12 hours

Hardware:
- Windows
- CPU only
- 16 GB RAM
- SSD

RAM:
≤ 4 GB

Storage:
≤ 5 GB

Crash recovery:
≤ 5 minutes loss

SQLite:
- WAL
- busy_timeout=3000
- foreign_keys=ON

---

## 24. Failure Handling

Audio feedback:
hard mic mute

Manual interrupt:
ESC stops TTS/thinking

STT garbage:
confidence-based rejection

Queue overflow:
queue-specific policy

Mic disconnect:
PortAudioError
→ RECONNECTING
→ retry 2/4/8/16 sec

DB lock:
SQLite retry + app retry

Correction ambiguity:
valid / incomplete / contradictory

Correction window:
500–1000 ms

Only final stable correction persists.

---

## 25. State Model

Primary Session States:
- BOOTING
- LISTENING
- THINKING
- SPEAKING
- RECONNECTING
- AWAITING_CORRECTION

Rule 60 — Failure alarms are health states, not primary session states

Health States:
- HEALTHY
- DEGRADED
- FAILED

Example failure:
failure_reason = DEVICE_RECOVERY_FAILED

This prevents session-state explosion.

---

## 26. Frozen Architecture Rules

- Modules communicate only through contracts
- No cross-module state mutation
- No business logic in main.py
- DB access only via repositories
- Critical learning events persist quickly
- Derived state checkpoints periodically
- Learning updates reversible
- Raw audio bounded
- Event consumers stream, never accumulate
- Overflow policy queue-specific

---

## 27. V1 Implementation Strategy

Phase 1:
Audio → Perception → Rule-based ChildBrain → TTS

No heavy LLM.

Reason:
Current curriculum mostly:
- sounds
- alphabets
- syllables

Phase 2:
Add LLM for:
- long conversation
- reasoning
- advanced memory dialogue

---

## 28. Explicit V1 Non-Goals

No:
- full duplex audio
- wake word
- tool calling
- browser automation
- GPU training
- hot-loop LoRA training
- heavy 7B+ local LLM
- raw audio archival

---

## 29. Project Status

Completed:
- Requirement Gathering
- Functional Requirements
- NFR
- Failure Handling
- HLD
- Repository Structure

Pending:
- Sequence diagrams
- Low-level design
- Test strategy
