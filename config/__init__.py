"""Typed configuration (LLD v1.2). Plain dataclasses, no vendor deps.

All capacities/constants are defined here and fixed after bootstrap (Rule L15).
Tuning constants (decay λ, γ, ε, VAD thresholds) are placeholders to be calibrated
on target hardware — see LLD §18 open items.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QueueConfig:
    audio_capacity: int = 100          # ~2 s @20 ms — absorbs CPU hiccups (LLD §4, Issue 5)
    event_capacity: int = 256          # total (LLD §4)
    event_critical_reserved: int = 64  # Rule L14 — reserved CRITICAL region
    persistence_capacity: int = 512


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16000
    frame_ms: int = 20
    input_gain: float = 5.0                 # boost low mic (measured speech ~0.01 -> ~0.05)
    vad_energy_threshold: float = 0.012     # on GAINED signal: above boosted ambient, below boosted speech
    vad_min_speech_ms: int = 120            # placeholder (calibrate)
    end_silence_ms: int = 350               # trailing silence to end an utterance
    preroll_ms: int = 150                   # frames kept BEFORE speech-start (capture soft onsets)
    playback_block_ms: int = 50            # chunked playback → interrupt ≤200 ms (Rule 38/L10)


@dataclass(frozen=True)
class LearningConfig:
    # EMA adaptive weight bounds (RGS §8: 0.1 ≤ w ≤ 0.5)
    alpha_min: float = 0.1
    alpha_max: float = 0.5
    alpha_base: float = 0.2
    k_conf: float = 0.2
    k_sev: float = 0.1
    # Forgetting (RGS §9, Rule 22)
    lambda_time: float = 1.0e-7            # per-ms time decay (placeholder, slow)
    lambda_interference: float = 0.05      # placeholder
    forgetting_ratio_max: float = 0.2      # forgetting ≤ learning/5 (Rule 22)
    confusion_increment: float = 0.1       # confusion-map bump on a validated correction


@dataclass(frozen=True)
class ConfidenceConfig:
    # Zones (RGS §13): <0.15 NOISE; 0.15–0.50 AMBIGUOUS; >0.50 VALID
    noise_max: float = 0.15
    ambiguous_max: float = 0.50
    # Fusion weights (RGS §12): short utterances weight acoustic higher; long weight STT
    w_stt_short: float = 0.4
    w_acoustic_short: float = 0.6
    w_stt_long: float = 0.7
    w_acoustic_long: float = 0.3


@dataclass(frozen=True)
class AcousticConfig:
    max_templates_per_token: int = 5       # RGS §17 (N=5)
    gamma: float = 1.0                      # distance→confidence: exp(-γ·d) (placeholder)
    redundancy_epsilon: float = 0.05       # DTW redundancy threshold (placeholder)


@dataclass(frozen=True)
class ShutdownConfig:
    sla_seconds: float = 5.0               # Rule L12


@dataclass(frozen=True)
class MemoryConfig:
    ram_ceiling_bytes: int = 4 * 1024 ** 3  # NFR ≤4 GB (RGS §23)
    warn_ratio: float = 0.80                # Rule L11
    critical_ratio: float = 0.90


@dataclass(frozen=True)
class CorrectionConfig:
    debounce_window_ms_min: int = 500       # RGS §24 — single-correction debounce, NOT a state timeout
    debounce_window_ms_max: int = 1000


@dataclass(frozen=True)
class SupervisorConfig:                     # AudioSupervisor reconnect policy (RGS §24)
    backoff_ms_schedule: tuple[int, ...] = (2000, 4000, 8000, 16000)   # retry 2/4/8/16 s
    jitter_ratio: float = 0.0               # Rule I27 — ±ratio jitter; 0 = off (deterministic)


@dataclass(frozen=True)
class BrainConfig:                          # ChildBrain pedagogy thresholds (LLD §8.4)
    mastered_threshold: float = 0.85
    curious_threshold: float = 0.40
    confusion_threshold: float = 0.50       # enter confusion mode (Rule I19)
    confusion_exit_threshold: float = 0.40  # exit confusion mode — hysteresis (Rule I19)


@dataclass(frozen=True)
class AppConfig:
    alphabet_mode: bool = True              # Stage 1: constrain recognition to A-Z (grammar)
    queue: QueueConfig = QueueConfig()
    audio: AudioConfig = AudioConfig()
    learning: LearningConfig = LearningConfig()
    confidence: ConfidenceConfig = ConfidenceConfig()
    acoustic: AcousticConfig = AcousticConfig()
    shutdown: ShutdownConfig = ShutdownConfig()
    memory: MemoryConfig = MemoryConfig()
    correction: CorrectionConfig = CorrectionConfig()
    brain: BrainConfig = BrainConfig()
    supervisor: SupervisorConfig = SupervisorConfig()
