# Audio fixtures (TS §10)

Hybrid fixture strategy (Rule T6): synthetic frames (silence / noise / burst — Rule T7)
generated in-test, plus real WAVs under:

- `clean/` — clean teacher pronunciations
- `noisy/` — background-noise variants
- `edge/`  — clipped / very short / overlapping edge cases

Each WAV requires sidecar metadata (Rule T8): `token`, `duration`, `noise_level`,
`expected_signal_type`. WAVs are added during the adapters/integration phase.
