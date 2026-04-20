# Architecture

## Data flow

```
Audio source ──▶ Diarization ──┐
                               ├─▶ Aligner ─▶ Segments ─▶ Sinks (UI + files)
              ──▶ ASR ─────────┘
```

Both diarization and ASR see the same audio independently, then are
joined by `pipeline.align` based on word ↔ turn time overlap.

## Canonical types (`listener.output.transcript`)

- **Word**: `start`, `end`, `text`, optional `confidence`
- **Segment**: one speaker, contiguous text, list of Words
- **Transcript**: ordered list of Segments + metadata

Every pipeline produces a Transcript; every writer consumes one.

## Pipelines

### Batch (`listener.pipeline.batch`)
1. `FileSource.load_full` → mono float32 ndarray @ 16 kHz
2. `BatchDiarizer.diarize` (pyannote 3.1) → `[(start, end, raw_label)]`
3. `WhisperCppASR.transcribe` (large-v3) → `[Word]`
4. `normalize_speaker_labels` → `Speaker N` strings
5. `align(words, turns)` → `[Segment]`
6. `write_all(transcript, session_dir)` + copy source audio

### Live (`listener.pipeline.live`)
1. `MicSource.stream` produces 0.5s chunks
2. Chunks fan out (asyncio queues) to:
   - `StreamDiarizer` (diart, ~1s latency, emits turns incrementally)
   - `WhisperCppASR` over rolling 3s windows with 0.5s overlap
   - `WavArchiver` writing to disk
3. A coordinator joins the latest words to the most-overlapping current turn
   and emits Segments to subscribers (web WebSocket).
4. On stop: re-run alignment over the complete word & turn history for the
   final transcript, then `write_all`.

## Web (`listener.web`)

- `GET /` renders `templates/index.html`
- `WS /stream` pushes JSON messages: `{"type": "segment", "segment": {...}}`
- Browser renders Segments with speaker-colored left borders
  (color palette duplicated in `output/colors.py` and `static/app.js` —
  keep them in sync).

## Sessions

`sessions/<YYYY-MM-DD_HHMMSS>[_label]/`:
- `audio.wav` — raw archive (live) or copy (batch)
- `transcript.txt` — human readable
- `transcript.json` — structured, full word timings
- `transcript.vtt`, `transcript.srt` — subtitles

## Models

All loaded from `./models/` (no network at runtime). See `scripts/download_models.sh`
for the manifest. `config.Settings` holds the canonical paths.

## Why these choices

- **whisper.cpp via pywhispercpp**: Metal acceleration on M-series, no Python
  ML stack overhead, fast cold-start. Word timestamps available.
- **pyannote 3.1 batch + diart live**: same underlying segmentation +
  embedding models in both modes → consistent speaker partitioning, and
  the live transcript is a strict subset of what the batch re-pass would
  produce.
- **FastAPI + plain JS**: zero build step, single process, single language.
- **uv + Python 3.11**: pyannote/diart + torch are well supported here.
