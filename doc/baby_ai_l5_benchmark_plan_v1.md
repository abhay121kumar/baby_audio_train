# Baby AI — L5 Engine Benchmark Plan (v1)

> Executes the deferred **Rule L5** (engine selection is benchmark-driven). Produces the data
> needed to freeze the concrete STT / TTS / acoustic-matcher adapters and finalize `app/container`.
> Core stays engine-agnostic regardless (Rule L6/T9); this only pins the adapter classes.

## ⚠️ Rule 1 (everything on E:, never C:) — MANDATORY for this phase
`pip` installs to `C:\PythonXX\site-packages` and HuggingFace/torch model caches go to
`C:\Users\...\.cache` **by default**. Running L5 naively violates Rule 1. The harness avoids
this with an **E-drive virtual env + redirected caches**:

- venv: `E:\personal_project_2.o\baby_ai\.venv`
- `PIP_CACHE_DIR`, `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `TORCH_HOME`, `XDG_CACHE_HOME` → all under `E:\...\.venv\cache`

`scripts/bench/setup_env.ps1` sets all of these. Do not `pip install` benchmark engines into the
global C: interpreter.

## What I (the agent) can and cannot do
- ✅ Build the harness, recorder, metric runners, results schema (done).
- ✅ Run the acoustic micro-bench on synthetic/your recorded audio (no model download, no mic for synthetic).
- ❌ Record your voice (needs your mic) — `record_samples.py` is for you to run.
- ❌ Judge TTS naturalness (subjective) — captured as your 1–5 rating.
- ❌ Auto-install GB-scale models (your approval + E-drive venv required).

Benchmark numbers in the results table below are **TO BE FILLED by a real run** — none are fabricated.

---

## Candidates
| Stage | Candidate | Notes |
|-------|-----------|-------|
| STT (L5A) | `faster-whisper` (tiny/base, int8) | CTranslate2, CPU-efficient (expected front-runner) |
| STT (L5A) | `openai-whisper` (base) | reference; heavier on CPU |
| TTS (L5B) | `piper` | local neural, fast (expected front-runner) |
| TTS (L5B) | `pyttsx3` (SAPI) | zero model; robotic |
| Acoustic (L5C) | MFCC + DTW | LLD Rule L4 Phase-1 default (expected winner) |
| Acoustic (L5C) | embedding (optional) | only if MFCC accuracy insufficient |

## Test tokens (record ≥5 takes each, normal/fast/soft/emphasized)
`A, E, ae, ba, da, no, wrong, apple, ball, cat`

## Metrics & targets
| Stage | Metric | Target |
|-------|--------|--------|
| STT | cold start (model load) | < 2 s |
| STT | short-utterance latency | < 300 ms |
| STT | peak RSS | within ≤4 GB NFR budget |
| STT | accuracy on test tokens | high (report per-token) |
| TTS | first-audio latency | < 150–250 ms |
| TTS | interrupt stop latency | ≤ 200 ms (Rule 38) |
| TTS | peak RSS | low |
| TTS | naturalness | your 1–5 (≥3 acceptable) |
| Acoustic | match latency | low (CPU) |
| Acoustic | intra-token vs inter-token separation | clear margin |
| Acoustic | peak RSS | tiny |

## Procedure
1. `scripts/bench/setup_env.ps1` — create E-drive venv + caches, install chosen candidates.
2. `python scripts/bench/record_samples.py` — record tokens to `tests/fixtures/audio/clean/` + metadata (Rule T8).
3. `python scripts/bench/bench_stt.py --candidate faster-whisper --model tiny` → `scripts/bench/results/stt_*.json`.
4. `python scripts/bench/bench_tts.py --candidate piper` → `scripts/bench/results/tts_*.json`.
5. `python scripts/bench/bench_acoustic.py` → `scripts/bench/results/acoustic_*.json`.
6. Fill the results table below; pick winners by the targets.

## Decision criteria (freeze after data)
- STT: lowest short-utterance latency that meets accuracy + RAM. Tie → smaller RAM.
- TTS: meets interrupt-stop ≤200 ms AND first-audio <250 ms AND naturalness ≥3.
- Acoustic: MFCC+DTW unless separation margin is inadequate, then embedding.

## Results (FILL FROM A REAL RUN — empty = not yet measured)
### L5A — STT
| candidate | model | cold start | short-utt p50 | short-utt p95 | peak RSS | accuracy | verdict |
|-----------|-------|-----------|---------------|---------------|----------|----------|---------|
| faster-whisper | tiny |  |  |  |  |  |  |
| faster-whisper | base |  |  |  |  |  |  |
| openai-whisper | base |  |  |  |  |  |  |

### L5B — TTS
| candidate | first-audio | interrupt-stop | peak RSS | naturalness (1–5) | verdict |
|-----------|-------------|----------------|----------|-------------------|---------|
| piper |  |  |  |  |  |
| pyttsx3 |  |  |  |  |  |

### L5C — Acoustic
| matcher | match latency | intra mean | inter mean | margin | peak RSS | verdict |
|---------|---------------|-----------|-----------|--------|----------|---------|
| mfcc+dtw |  |  |  |  |  |  |
| embedding |  |  |  |  |  |  |

## Frozen choices (after run)
- STT engine: _TBD_  · TTS engine: _TBD_  · Acoustic matcher: _TBD_
- Then: Phase 4H adapters (behind ISTT/ITTS/IAudioInput/IAudioOutput/IAcousticMatcher) → app/container bootstrap.
