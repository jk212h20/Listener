# Listener — agent notes

Inherits all rules from `~/ActiveProjects/AGENTS.md`. Project-specific notes:

## Quick orientation
- `docs/architecture.md` — data flow, module responsibilities, design rationale
- `docs/milestones.md` — what's done (M0), what's next (M1 batch, then M2 live)
- `pyproject.toml` — single source of truth for deps; `uv sync` to install

## Conventions
- All time values in transcript types are **seconds (float)** since session start.
- All audio buffers are **mono float32 @ 16 kHz** unless explicitly noted.
- Speaker labels in stored Transcripts are always normalized to
  `"Speaker N"` (1-indexed). Raw pyannote labels (`SPEAKER_00`) live only
  inside the diarize/* modules; `pipeline.align.normalize_speaker_labels`
  is the boundary.
- New code: type hints, ruff-clean, tests for any pure logic.

## Models
- All model files live in `./models/` (gitignored). Re-fetch via
  `./scripts/download_models.sh` (idempotent, skips existing files).
- pyannote models are **gated** — first download requires HF license
  acceptance with the account whose token sits at `~/.cache/huggingface/token`.
- At runtime nothing should hit the network. If a load call needs to,
  fix the local config.

## Testing
- `uv run pytest` — fast unit tests (alignment, writers).
- `tests/fixtures/short.wav` — small two-speaker clip for integration
  tests (add when starting M1).

## Don't
- Don't auto-download models from inside the main app — keep network in
  the script.
- Don't bypass `pipeline.align` for the live pipeline's final pass; the
  batch-quality re-alignment is the whole reason live archives raw audio.
- Don't add a JS build step; the web UI is intentionally vanilla.
