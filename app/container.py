"""Composition root — wire the whole object graph (Rule 26: wiring only, no business logic).

Audio collaborators (perception source, speaker, audio input, device) are injected, so the
exact same graph runs with fakes (tests / dry-run) or real engine adapters (live). Nothing
here decides policy; it only constructs and connects.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import AppConfig
from core.enums import FailureReason, HealthState
from infrastructure.events import QueueEventSink
from infrastructure.queues import BoundedQueue, InterruptChannel, PriorityEventQueue
from modules.audio_supervisor import AudioSupervisor
from modules.child_brain import ChildBrain
from modules.correction_parser import CorrectionParser
from modules.learning_engine import LearningEngine
from modules.response_engine import ResponseEngine
from modules.session_manager import SessionManager
from storage.dbwriter import DBWriter, IntentApplier
from storage.repositories import (
    AcousticMemoryRepo,
    ChildStateRepo,
    ConfusionRepo,
    CorrectionsLogRepo,
    SessionHistoryRepo,
    TokenMasteryRepo,
)


@dataclass
class BabySystem:
    session_manager: SessionManager
    learning_engine: LearningEngine
    db_writer: DBWriter
    audio_supervisor: AudioSupervisor
    event_sink: QueueEventSink
    event_queue: PriorityEventQueue
    persistence_queue: BoundedQueue
    interrupt: InterruptChannel
    critical_pending: InterruptChannel
    db: Any


def build_baby_system(
    *,
    db: Any,
    clock: Any,
    perception: Any,        # IPerceptionSource
    speaker: Any,           # ISpeaker
    audio_in: Any,          # IAudioInput
    device: Any,            # IRecoverableDevice
    cfg: AppConfig | None = None,
    rng: Any = None,
) -> BabySystem:
    cfg = cfg or AppConfig()
    # Pass the per-thread connection GETTER (not one shared connection) so each thread that
    # touches the DB resolves its own connection — fixes the cross-thread sqlite3 crash (Rule 59).
    get_conn = db.connection

    # ── storage / cold lane (Rule 59) ────────────────────────────────────────
    repos = {
        "token_mastery": TokenMasteryRepo(get_conn),
        "acoustic_memory": AcousticMemoryRepo(get_conn),
        "corrections_log": CorrectionsLogRepo(get_conn),
        "child_state": ChildStateRepo(get_conn),
        "session_history": SessionHistoryRepo(get_conn),
        "confusion": ConfusionRepo(get_conn),
    }
    persistence_queue: BoundedQueue = BoundedQueue(cfg.queue.persistence_capacity)
    db_writer = DBWriter(persistence_queue, IntentApplier(repos), get_conn, clock)

    # ── queues / channels ────────────────────────────────────────────────────
    event_queue = PriorityEventQueue(cfg.queue.event_capacity, cfg.queue.event_critical_reserved)
    interrupt = InterruptChannel()
    critical_pending = InterruptChannel()
    event_sink = QueueEventSink(event_queue)

    # ── learning (T4) reads mastery/confusion, emits intents ─────────────────
    learning_engine = LearningEngine(
        event_queue=event_queue, persistence_queue=persistence_queue,
        token_reader=repos["token_mastery"], confusion_reader=repos["confusion"],
        clock=clock, cfg=cfg.learning,
    )

    # ── cognitive modules (T1) ───────────────────────────────────────────────
    brain = ChildBrain(token_reader=repos["token_mastery"],
                       confusion_reader=repos["confusion"], cfg=cfg.brain)
    response = ResponseEngine(rng=rng)
    parser = CorrectionParser(clock, cfg.correction)
    session_manager = SessionManager(
        perception=perception, brain=brain, response=response, parser=parser,
        speaker=speaker, audio_in=audio_in, events=event_sink, clock=clock,
        interrupt=interrupt, critical_pending=critical_pending,
    )

    # CRITICAL drop → degrade health (Rule L8) — wired after SM exists
    event_sink.set_on_critical_drop(
        lambda _e: session_manager.set_health(HealthState.DEGRADED, FailureReason.PERSISTENCE_DEGRADED))

    # ── device supervision (T3) ──────────────────────────────────────────────
    audio_supervisor = AudioSupervisor(
        device=device, events=event_sink, critical_pending=critical_pending,
        clock=clock, cfg=cfg.supervisor, rng=rng,
    )

    return BabySystem(
        session_manager=session_manager, learning_engine=learning_engine,
        db_writer=db_writer, audio_supervisor=audio_supervisor, event_sink=event_sink,
        event_queue=event_queue, persistence_queue=persistence_queue,
        interrupt=interrupt, critical_pending=critical_pending, db=db,
    )
