# ASR Landscape Lessons — Gemini/Chirp, Grok, Whisper → what NEXA learns (2026-07-04)

> User directive: study how production systems (Gemini, Grok) do speech recognition — system design,
> constraints, mistakes — and fold the lessons into NEXA's product development. Saved on E: (Rule 1).
> These are PUBLIC-DOC findings (web research 2026-07-04), mapped onto our own measured evidence.

## 1. What the big systems actually build

### Google Gemini — USM / Chirp
- **Input representation = LOG-MEL SPECTROGRAM** (not MFCC). Encoder = **Conformer** (convolution-augmented
  transformer: feed-forward + multi-head self-attention + convolution + feed-forward per block) →
  embeddings; decoder = CTC/RNN-T/LAS. Chunk-wise attention added for long-form audio.
- Scale: ~2B params, **12M hours of speech**, 300+ languages. Chirp = fine-tuned USM; Gemini uses USM.
- Their bet: the representation is **LEARNED from massive data**, never hand-designed; attention (global
  context) + convolution (local detail) because speech cues are both local (bursts/transitions) and global.

### xAI Grok voice
- **End-to-end full-duplex speech-to-speech** — ONE model, not the STT → LLM → TTS chain; sub-second
  latency comes from removing the chain. Two-layer design separating sound (voice) from behavior (persona).
- Built **in-house: their own VAD (DASP), their own audio tokenizer**, their own duplex engine. The capture
  front-end is treated as a first-class product component, not an afterthought.

### OpenAI Whisper (the documented failure case)
- Generative encoder-decoder transformer. **Documented hallucination problem: short/ambiguous/non-speech
  audio induces plausible-but-wrong output** (model design + weakly-labeled training data + input ambiguity).
  Mitigations in the literature: strong VAD in front, post-filtering of frequent hallucinations — reduced,
  never eliminated.

## 2. Lessons mapped to NEXA (each tied to OUR measured evidence)

**L1 — MFCC is legacy; the industry input is log-mel.** MFCC = DCT-compressed log-mel keeping ~12 coeffs;
the compression throws away fine spectral detail. OUR OWN Q4 (2026-07-04 diagnostic): Y/I discrimination
concentrates in C7-C10 — the highest-order cepstra we keep = the fine spectral detail MFCC is busiest
compressing. → **V2-feat set #2 = raw LOG-MEL (26-band) + same DTW**: cheap, deterministic, no neural,
a strict superset of MFCC's information, industry-aligned. Test before formants/LPC (set #3).
> **MEASURED UPDATE (same day, `.tmp/v2_coeff_sweep.py`): TESTED and NOT supported on the 2-way.** K=20/26
> MFCC tie K=13 at 85.7% ("too few coeffs" refuted); log-mel+DTW is WORSE (71.4%) because removing the DCT
> removes the C0-drop mechanism — level re-enters spread across all bands (the C0 lesson, distributed form).
> Log-mel works for USM because a LEARNED encoder learns what to ignore; with a fixed Euclidean metric,
> MFCC's decorrelation + C0-drop IS the feature selection. L1 demoted; industry input choice is coupled to
> industry's learned-encoder context. Lesson refined, not discarded: representation and METRIC/LEARNER are
> a package — you can't swap the input while keeping a fixed metric and expect the industry result.

**L2 — Representations are learned, not designed — but only at their scale.** USM needs 12M hours + TPUs;
we have n≈7-21/letter + CPU. We cannot copy the solution; we copy the SHAPE: richer input first (L1), and
if handcrafted fails the kill-criteria, a TINY learned embedding (V2-nn, contrastive on our captures) —
which is exactly the V2 plan's escalation path.

**L3 — Whisper's mistake validates our architecture choice.** Generative decoding on isolated tokens
hallucinates — we hit this LIVE (Whisper completing "A B C" → "A B C D E M"; removed initial_prompt,
switched alphabet mode to template matching). For isolated-letter recognition, DISCRIMINATIVE
template/prototype matching is the right class. Do not regress to a generative decoder for letters.
(F013's OOV-swallowing is our miniature of the same failure mode — closed-set matchers need open-set
rejection, which reject=25 only partially provides.)

**L4 — The capture front-end is product-critical (Grok builds VAD in-house).** Matches our F012 exactly:
the VAD-vs-guided preprocessing contract was worth 17 accuracy points on identical audio. Full-duplex
(mic open while speaking, echo-cancelled) is where product voice UX is going; our mic-suspend loop is the
v0 approximation and that's fine for now.

**L5 — Robustness comes from DATA COVERAGE, not metric tuning.** USM's multi-condition training at scale =
our multi-style enrollment + gated continual learning at micro scale (proven: U 53%→100% cross-session).
Multi-prototype-per-token = "cover the manifold with data" — now ALSO backed by our own measurement that
multimodality is universal (golden survey 2026-07-04: every vowel shows 2-split substructure 0.17-0.32).

**L6 — Don't compete on their axis.** Gemini/Grok are speaker-INDEPENDENT commodities. NEXA's product is
speaker-DEPENDENT personal adaptation (a digital child bonded to ONE teacher, improving from corrections).
The adaptation loop is the moat (strategy doc) — the big systems don't do per-user continual learning of
this kind. Their existence is not a threat to the niche; it defines it.

## 3. Sources (web, 2026-07-04)
- https://research.google/blog/universal-speech-model-usm-state-of-the-art-speech-ai-for-100-languages/
- https://www.infoq.com/news/2023/05/universal-speech-model/
- https://arxiv.org/pdf/2005.08100 (Conformer)
- https://medium.com/google-cloud/getting-started-with-chirp-the-googles-universal-speech-model-usm-on-vertex-ai-f54edaf4da93
- https://aiinsightsnews.net/grok-voice-mode/
- https://www.marktechpost.com/2026/04/18/xai-launches-standalone-grok-speech-to-text-and-text-to-speech-apis-targeting-enterprise-voice-developers/
- https://arxiv.org/abs/2501.11378 (Whisper hallucinations, non-speech)
- https://arxiv.org/pdf/2505.12969 (Calm-Whisper)
