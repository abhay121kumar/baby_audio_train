# Baby AI — Test Strategy Specification (TS v1.0)

## 1. Purpose
This document defines the complete test strategy for Baby AI.

Goal:
- reliability
- determinism
- regression safety
- architecture safety
- failure resilience

Designed for a real-time, event-driven, multi-threaded, producer-consumer voice learning system.

---

## 2. Testing Philosophy
### Rule T1 — Hybrid Risk-Based Testing
Testing priority depends on architectural risk, not code size.

### Tier 1 — Zero-Tolerance Core
- SessionManager
- Queue System
- DBWriter
- LearningEngine
- Interrupt Channel
- Retry Logic

Coverage target: 90–100% behavior coverage.

### Tier 2 — Medium Risk
- PerceptionEngine
- CorrectionParser
- Audio Supervisor
- Acoustic Template Manager

Coverage target: 70–85%.

### Tier 3 — Low Risk
- CLI formatting
- logs
- startup banners

Regression coverage only.

---

## 3. Test Pyramid
### Rule T2 — Balanced Pyramid
- Unit: 45%
- Integration: 35%
- E2E + Chaos: 20%

### Rule T3
Percentages represent engineering emphasis, not raw test count.

---

## 4. Unit Test Strategy
Goal: deterministic logic.
No threads, no hardware, no real DB.

Target: full suite < 5 sec.

### Domains
1. LearningEngine math
- EMA
- dynamic learning weight
- decay
- confusion penalties
- bias vectors

2. Session State Machine
- legal transitions
- illegal transitions

3. Correction Parser
- valid corrections
- false positives

4. Perception Classification
- NOISE
- AMBIGUOUS_SPEECH
- VALID_SPEECH

5. Queue policies
- drop oldest
- coalescing
- interrupt priority

---

## 5. Integration Test Strategy
Target: < 2–5 min.

1. Audio Queue Producer/Consumer
- bounded capacity
- overflow behavior

2. SessionManager + PerceptionEngine
- routing validation

3. Learning + Persistence
- correction event pipeline

4. DBWriter + SQLite
- WAL
- retries
- pending retry slot
- coalescing

5. Interrupt + SessionManager
- THINKING
- SPEAKING
- AWAITING_CORRECTION

---

## 6. E2E Strategy
Scenario 1 — Normal Lesson
Teacher says A -> Baby says A

Scenario 2 — Correction Loop
Teacher says A -> Baby says E -> Correction -> mastery update

Scenario 3 — Ambiguous Speech
Expected response: Again?

---

## 7. Chaos Testing
1. Mic Disconnect
2. DB Lock Storm
3. Queue Saturation
4. Interrupt During TTS

Critical SLA:
Interrupt latency <= 200 ms

---

## 8. Test Environment
### Rule T4 — Hybrid Environment

Environment 1 — Fast Mocked Suite
- mocked audio
- mocked TTS
- mocked STT
- mocked failures

Targets:
- Unit < 5 sec
- Integration < 5 min

Environment 2 — Hardware Sanity Suite
- real mic
- real speaker
- real PortAudio

Tests:
- device init
- VAD
- TTS
- interrupt
- supervisor recovery

---

## 9. Test Cadence
### Rule T5 — Multi-Cadence Testing

Fast Cadence
- save / commit
- unit + critical integration

Smoke Cadence
- pre-merge
- full mocked + hardware sanity

Soak Cadence
- nightly / weekly
- 4–12 hour stability tests

---

## 10. Audio Fixtures
### Rule T6 — Hybrid Fixture Strategy
Use:
- synthetic frames
- real wav fixtures

### Rule T7 — Synthetic Classes
Required:
- silence
- noise
- burst

### WAV Structure
tests/fixtures/audio/
- clean/
- noisy/
- edge/

### Rule T8 — WAV Metadata Required
Metadata includes:
- token
- duration
- noise level
- expected signal type

---

## 11. Dependency Strategy
### Rule T9 — Core Depends Only on Interfaces
Core must never directly depend on:
- sounddevice
- whisper
- sqlite
- OS APIs

Interfaces:
- IAudioInput
- IAudioOutput
- ISTT
- ITTS
- IDatabase
- IClock

### Rule T10 — Time Must Be Injectable
Never hardcode time.time().
Use IClock.

---

## 12. Failure Injection
### Rule T11 — Fault Injection Hooks
Enabled only in test mode.

Supported faults:
- audio disconnect
- DB lock
- queue saturation
- interrupt timing
- garbage STT

### Rule T12
Use injectable clock, never wall-clock sleeps.

### Rule T13 — Severity Coverage
Test:
- recoverable
- degraded
- terminal failures

---

## 13. Coverage Policy
### Rule T14 — Risk-Based Coverage
Primary metric:
- behavior coverage

Secondary metric:
- line coverage

Tier 1:
- behavior 95–100%
- line 85–95%

Tier 2:
- behavior 80–90%
- line 70–85%

Tier 3:
- regression only

### Rule T15 — Compound Scenario Coverage
Examples:
- DB lock + interrupt
- queue saturation + reconnect
- ambiguous speech + correction

### Rule T16 — Coverage Dashboard
Track:
1. line coverage
2. scenario coverage
3. chaos coverage

---

## 14. Regression Strategy
### Rule T17 — Mandatory Regression Lock
Workflow:
1. reproduce bug
2. failing test
3. fix
4. green
5. keep forever

### Rule T18 — Test Root Cause
Regression tests must validate root invariant.

### Rule T19
Every escaped bug updates:
- scenario matrix OR
- chaos matrix OR
- invariant suite

---

## 15. Release Gates
### Rule T20 — Balanced Merge Gate
Merge only if relevant verification passes.

### Rule T21 — Impact-Based Test Selection
Run tests based on changed subsystem.

Gate 2:
No critical regression failures.

Gate 3:
Coverage unchanged or improved.

### Rule T22
Coverage regression needs justification.

Gate 4:
Architecture preserved:
- bounded queues
- single DB writer
- hot path non-blocking
- duplex isolation
- adapter boundaries

### Rule T23 — No Architecture Drift
HLD violations block merge.

Gate 5:
Static checks:
- lint
- formatting
- type checks
- import cycle checks

---

## 16. Release vs Merge
Merge:
daily integration

Release:
milestone candidate

Release requires:
- full suite
- hardware suite
- chaos suite
- soak tests

### Rule T24
Soak tests are release-level gates, not merge-level.

---

## 17. Definition of Done
Feature is done only if:

- Requirement implemented
- State transitions correct
- Failure paths handled
- Relevant tests pass
- Regression-safe
- No HLD violation
- Adequate observability

---

## 18. Completion Status
Test Strategy is complete and frozen.
