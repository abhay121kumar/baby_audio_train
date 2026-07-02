"""Bootstrap — assemble the LIVE system (real engines) and manage thread lifecycle.

Wiring only (Rule 26). Heavy adapter imports are local so this module imports cleanly even
before engines are installed. Threads: T1 SessionManager, T3 AudioSupervisor tick, T4
LearningEngine, T5 DBWriter (+ mic capture on the PortAudio callback thread T2).
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

from config import AppConfig
from app.container import BabySystem, build_baby_system


@dataclass
class RunningSystem:
    system: BabySystem
    perception_source: Any
    reporter: Any = None
    log_path: Any = None
    _stop: threading.Event = field(default_factory=threading.Event)
    _threads: list[threading.Thread] = field(default_factory=list)

    def start(self) -> None:
        s = self.system
        self.perception_source.start()                      # opens mic (T2 callback)
        s.session_manager.start()                           # BOOTING → LISTENING
        if self.reporter is not None:
            self.reporter.banner()
        self._spawn("dbwriter", s.db_writer.run)
        self._spawn("learning", s.learning_engine.run)
        self._spawn("supervisor", lambda: self._supervisor_loop(s))
        self._spawn("session", lambda: s.session_manager.run(self._stop))

    def _supervisor_loop(self, s: BabySystem) -> None:
        while not self._stop.is_set():
            s.audio_supervisor.tick()
            self._stop.wait(0.2)

    def _spawn(self, name: str, target) -> None:
        t = threading.Thread(target=target, name=name, daemon=True)
        t.start()
        self._threads.append(t)

    def stop(self) -> None:                                 # graceful (Rule L12 budget applies)
        self._stop.set()
        self.system.db_writer.stop()
        self.system.learning_engine.stop()
        self.perception_source.stop()
        for t in self._threads:
            t.join(timeout=5.0)
        self.system.db.close()


def build_live_system(db_path: str, cfg: AppConfig | None = None,
                      stt_model: str = "base.en", verbose: bool = True) -> RunningSystem:
    """Construct the real graph. Imports concrete engines lazily (must be installed).

    verbose=True installs a console reporter (live mic meter + captured text + baby replies).
    """
    cfg = cfg or AppConfig()
    from app.console import ConsoleReporter, LoggingPerceptionSource, LoggingSpeaker
    from core.dto import UtteranceDTO
    from infrastructure.acoustic import MfccDtwMatcher
    from infrastructure.clock import SystemClock
    from infrastructure.audio_io import SoundDeviceInput, SoundDeviceOutput
    from infrastructure.queues import BoundedQueue
    from infrastructure.stt import FasterWhisperSTT
    from infrastructure.tts import Pyttsx3TTS
    from modules.audio_engine import ConcreteSpeaker, MicPerceptionSource
    from modules.perception import PerceptionEngine
    from storage.connection import SqliteDatabase

    clock = SystemClock()
    audio_in = SoundDeviceInput(clock, sample_rate=cfg.audio.sample_rate,
                                frame_ms=cfg.audio.frame_ms,
                                energy_threshold=cfg.audio.vad_energy_threshold,
                                input_gain=cfg.audio.input_gain)
    tts = Pyttsx3TTS()
    audio_out = SoundDeviceOutput(sample_rate=tts.sample_rate, block_ms=cfg.audio.playback_block_ms)
    stt = FasterWhisperSTT(model_size=stt_model, clock=clock)
    if verbose:
        print(f"engines: stt=faster-whisper({stt_model}) tts=pyttsx3 audio=sounddevice")

    # Acoustic recognition (Rule 8): load enrolled templates ONCE here on the main thread (RAM,
    # read-only thereafter) and pre-warm the matcher's lazy caches, so T1 never does a DB read nor
    # races on first use. PerceptionEngine then decides letters via the SAME shared producer the
    # standalone live test uses.
    db = SqliteDatabase(db_path)
    matcher = MfccDtwMatcher()
    enrolled = _load_templates(db)
    if verbose:
        print(f"acoustic: enrolled letters = {' '.join(sorted(k.upper() for k in enrolled)) or '(none)'}")
    if enrolled:
        try:                                                # build mel/DCT caches off the hot thread
            matcher.extract_features(UtteranceDTO("warm", b"\x00\x00" * cfg.audio.sample_rate,
                                                  cfg.audio.sample_rate, 0, 1000, 1000))
        except Exception:
            pass
    perception_engine = PerceptionEngine(stt=stt, clock=clock, conf_cfg=cfg.confidence,
                                         matcher=matcher, enrolled=enrolled,
                                         alphabet_mode=cfg.alphabet_mode)
    frame_queue = BoundedQueue(cfg.queue.audio_capacity, drop_oldest=True)   # Audio Queue (drop oldest)
    reporter = ConsoleReporter(cfg.audio.vad_energy_threshold) if verbose else None
    mic = MicPerceptionSource(audio_in=audio_in, perception=perception_engine,
                              clock=clock, frame_queue=frame_queue, cfg=cfg.audio,
                              frame_observer=(reporter.meter if reporter else None),
                              on_capture_stats=(reporter.on_capture_stats if reporter else None),
                              end_silence_ms=cfg.audio.end_silence_ms,
                              preroll_ms=cfg.audio.preroll_ms, frame_ms=cfg.audio.frame_ms)
    base_speaker = ConcreteSpeaker(tts, audio_out)
    perception_source = LoggingPerceptionSource(mic, reporter) if reporter else mic
    speaker = LoggingSpeaker(base_speaker, reporter) if reporter else base_speaker

    class _Device:                                          # IRecoverableDevice (mic restart)
        def try_reconnect(self) -> bool:
            try:
                audio_in.stop()
                perception_source.start()
                return True
            except Exception:
                return False

    system = build_baby_system(db=db, clock=clock, perception=perception_source,
                               speaker=speaker, audio_in=audio_in, device=_Device(), cfg=cfg)
    return RunningSystem(system=system, perception_source=perception_source, reporter=reporter)


def _load_templates(db) -> dict:
    """token_id -> [feature blobs] from acoustic_memory; read once here (caller's thread), then RAM-only."""
    from storage.repositories import AcousticMemoryRepo
    conn = db.connection()
    acoustic = AcousticMemoryRepo(db.connection)
    enrolled: dict[str, list[bytes]] = {}
    for (token_id,) in conn.execute("SELECT DISTINCT token_id FROM acoustic_memory").fetchall():
        enrolled[token_id] = [t.vector_blob for t in acoustic.list_for_token(token_id)]
    return enrolled
