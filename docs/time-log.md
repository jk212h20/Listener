# Feature time predictions vs. actuals

Started: 2026-04-19 21:03 local time.

| # | Feature | Predicted | Actual | Notes |
|---|---|---:|---:|---|
| 1 | M4b — Forced alignment (wav2vec2 second pass) | 3h00 | _tbd_ | |
| 2 | Voiceprint sigils (Phase 1, visualization only) | 2h30 | _tbd_ | |
| 3 | Cross-session profile matching (Phase 2 / M4c) | 3h30 | _tbd_ | |
| **Total (sequential)** | | **9h00** | _tbd_ | |
| **Total (orchestrated, with parallelism)** | | **~6h00** | _tbd_ | M4b can run while sigils are being built; M4c depends on sigils for the embedding-store and on M4b for cleaner turn boundaries. |

## Orchestration plan

- **Wave A (parallel)**: M4b and Sigils Phase 1 are independent.
  - M4b touches: pipeline (new alignment pass), one new model file, batch.py + live.py finalization paths.
  - Sigils touch: new `output/voiceprint.py`, new `diarize/embeddings.py`, output writer, web/static.
  - Only overlap: both end up touching `pipeline/batch.py` and `pipeline/live.py:_post_diarize`. Resolved by serializing those edits at the end of each.
- **Wave B (after both)**: M4c builds on the embedding extraction from sigils + the cleaner segmentation from M4b.

## Definition-of-done per feature

- M4b: tests pass; running batch transcribe on `tests/fixtures/two_speakers.wav` shows word timestamps shifted to forced-alignment values (per a printed diff); residual leaks on the 164752 session reduced or gone.
- Sigils: a deterministic SVG renders in the transcript pane next to each `Speaker N` label; same speaker → same sigil within a session.
- M4c: a profile store JSON file exists; on second pass through the same audio, speakers get the same auto-generated names; UI exposes rename/merge.
