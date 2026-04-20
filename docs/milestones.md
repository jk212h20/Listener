# Milestones

## M0 — Scaffold ✅
- Repo layout, pyproject, gitignore
- Canonical `Transcript`/`Segment`/`Word` types
- All output writers (txt/json/vtt/srt) + tests
- Aligner (turns × words → segments) + tests
- CLI shell with three commands
- FastAPI app shell + static UI
- Model download script

## M1 — Batch pipeline (file in, transcript out) ✅
1. ✅ `FileSource.load_full` (soundfile + torchaudio resample to 16 kHz mono)
2. ✅ `WhisperCppASR.load` + `.transcribe` (token_timestamps=True,
   max_len=1, split_on_word=True → one Word per whisper.cpp segment)
3. ✅ `BatchDiarizer.load` + `.diarize` (pyannote 3.1 with config patched
   in-memory to point at local segmentation/embedding files; no network)
4. ✅ `pipeline.batch.run_batch` end-to-end
5. ✅ CLI `transcribe` wired up with optional `--speakers N`
6. ✅ Integration test on `tests/fixtures/two_speakers.wav` (synthetic
   `say` fixture: Samantha + Daniel alternating, 16s)

### Issues fixed during M1
- **torchaudio incompat**: pyannote 3.4 uses `torchaudio.AudioMetaData`
  (removed in torchaudio 2.6). Pinned `torch>=2.4,<2.6` and
  `torchaudio>=2.4,<2.6` in pyproject.
- **pyannote config refers to HF repos**: pipeline config refers to
  segmentation/embedding by HF repo IDs. `BatchDiarizer._patch_config`
  rewrites them to local file paths so we load entirely from `./models/`
  (no network, no HF cache dependency).
- **Zero-duration words at turn boundaries**: whisper.cpp can emit a word
  with `start == end` exactly on a pyannote turn boundary, producing zero
  overlap with both adjacent turns. `align._speaker_for_word` now falls
  back to nearest-turn-by-midpoint when no positive overlap exists. Tests
  added in `test_align.py`.
- **Cosmetic**: pywhispercpp `Model.__del__` raises at interpreter
  shutdown. `WhisperCppASR.__del__` silences it.

**Definition of done**: ✅ `listener transcribe two_speakers.wav -n 2`
produces a session with `Speaker 1` / `Speaker 2` correctly alternating.
Full pipeline runs in ~10s on M4 Max for a 16s clip (large-v3 + pyannote).

## M2 — Live pipeline ✅
1. ✅ `MicSource` (one-shot capture) + `diart.MicrophoneAudioSource` (live stream)
2. ✅ `WavArchiver` (incremental soundfile writer, context manager)
3. ✅ `StreamDiarizer` wraps diart `SpeakerDiarization` + `StreamingInference`
   in a daemon thread; loads pyannote models from local files
4. ✅ `LivePipeline` coordinator:
   - Subscribes to diart's audio Rx observable for fan-out
   - Writes every chunk to `WavArchiver`
   - Buffers chunks; dispatches `live_chunk_seconds` (3s) snapshots to a
     ThreadPoolExecutor running `WhisperCppASR.transcribe`
   - Maintains cumulative annotation; aligns new words against current turns
   - Emits Segments via `on_segment(callback)`
5. ✅ `/stream` WebSocket: per-client asyncio queue, history replay for late
   joiners, thread-safe broadcast from worker thread via `call_soon_threadsafe`
6. ✅ Final pass on `stop()`: re-align complete word + turn history,
   `write_all` to session dir
7. ⏳ Browser: handle late-arriving label corrections (deferred — not yet
   needed; final transcript on stop is authoritative)

### Issues fixed during M2
- **diart `_queue.Empty` on shutdown**: diart's mic source busy-waits on a
  `SimpleQueue` that raises `Empty` when closed. `StreamDiarizer.stop` sets
  a `_stop_requested` flag; the worker thread's exception handler
  downgrades the expected `Empty` to debug log instead of an error.
- **Audio chunk shape from diart**: diart emits `(1, N)` channels-first
  arrays. `LivePipeline._on_audio_chunk` normalizes to `(N,)` mono.
- **Live logging**: added periodic mic level meter and per-segment log lines
  to `LivePipeline` so users get feedback the pipeline is alive.

**Definition of done**: ✅ `listener live` opens mic, serves UI on
localhost, streams real Segments over WebSocket as you speak, Ctrl-C writes
full session. Verified end-to-end with a websockets client subscriber
receiving real transcribed segments live.

## M3 — Live UI + always-on server ✅
1. ✅ UI feedback:
   - Volume meter (gradient bar + peak hold) on every mic chunk
   - Active-speakers strip with pulsing chips per current speaker
   - Live word ticker (per-ASR-job words spread over wallclock window)
   - Color-coded segment cards in scrollable transcript pane
   - Background "beat" radial gradient driven by RMS, tinted by current speaker
2. ✅ Throughput fixes (medium-model live transcription holds 100% RT, ~0% CPU):
   - **Buffer-drain dispatch**: `_maybe_dispatch_asr` drains entire pending
     buffer (capped at 30s) instead of fixed 3s slices; called both on new
     audio AND when ASR completes. Eliminates the 8s/min lag drift.
   - **Custom mic source** (`audio/source.py:MicCaptureSource`): replaced
     diart's busy-wait `MicrophoneAudioSource` with a proper threaded
     `sounddevice.InputStream` + `queue.Queue` that lets the audio thread
     deliver chunks reliably. Previously dropped ~10% of audio under load.
   - **Defer diarization to stop** (default): live path runs ASR only;
     pyannote 3.1 batch runs on archived `audio.wav` after stop. Removes
     diart's 1100% CPU spike entirely; live UI labels everything as
     `Speaker ?` until finalize. `--live-diarize` flag re-enables old
     behavior for back-compat.
3. ✅ Always-on server (`SessionManager` in `web/sessions.py`):
   - Server starts in `idle` mode, no model loaded, ~0% CPU
   - REST API: `/api/control/{start,pause,resume,stop}`,
     `/api/sessions[/{id}[/files/{name}|/reveal]]`, `DELETE /api/sessions/{id}`
   - Lifecycle states: idle → starting → live ⇄ paused → stopping →
     finalizing → idle. Finalize runs in a background thread so UI never
     blocks; sidebar shows yellow "finalizing" badge until done.
   - Sessions list rebuilt from disk; survives server restarts.
4. ✅ Sidebar UI:
   - Sessions list (newest first) with label / when / duration / segment +
     speaker counts. Live session has green left-bar; finalizing has
     pulsing yellow.
   - `+ New Session` form: label, model picker (small/medium/large-v3),
     live-diarize toggle.
   - Idle state: empty hint with `+ New Session` CTA.
   - Live state: meter row + speakers strip + ticker + transcript pane,
     plus pause/stop controls. Spacebar = pause toggle.
   - Review state (past or finalized session): transcript body, header
     with downloads (.txt/.json/.vtt/.srt/audio.wav), Open in Finder, Delete.
   - Toast notifications, mobile sidebar (hamburger), dark-mode-only.
5. ✅ CLI: `--asr-model {small|medium|large-v3}` flag on both `live` and
   `transcribe`. `listener serve` alias. `--auto-start` flag preserves the
   old single-session behavior for scripts.
6. ✅ WS heartbeat (10s) keeps the connection alive during long pyannote
   finalization (which holds the GIL ~50s).

### Issues fixed during M3
- **diart busy-wait**: see #2 above. Logged separately in
  `~/ActiveProjects/AGENTS.md` should we ever need to revisit.
- **Event loop closed race on shutdown**: diart annotations still firing
  after uvicorn closed the loop. `_Hub.shutdown()` + `_schedule()` helper
  no-ops once loop is None/closed.
- **Starlette TemplateResponse signature**: newer Starlette requires
  `(request, name, context)` positional.
- **Spinner-stuck on review pane**: after finalize completed, the
  "diarizing speakers…" spinner kept rotating. Fixed by gating spinner on
  `finalizing && n_segments == 0` so it goes away the moment a transcript
  exists.
- **Clock kept ticking after stop**: review topbar uses recorded
  `duration` from disk for non-active sessions instead of wallclock diff.

**Definition of done**: ✅ Always-on server running idle at 0% CPU. Click
+ New Session in browser → live transcription appears in real time → click
⏹ Stop → sidebar shows finalizing badge → ~50s later transcript appears
in review pane with download buttons. Past sessions browsable from
sidebar; can delete or open in Finder.

## M4 — Diarization quality

Remaining issue from M3: speaker turn boundaries leak by 100–200ms, so
the last word of one speaker often ends up labeled as the next speaker
(and vice versa). See `docs/plans/M4-diarization-quality.md` for the full
plan. Sub-tasks:

- **M4a — Quick wins** (snap-to-silence + min-turn smoothing). ~1hr.
  No new models. See `docs/plans/M4a-quick-boundary-wins.md`.
- **M4b — Forced alignment** (wav2vec2 second pass). ~3hr, +360MB model.
  Single biggest quality jump (±200ms → ±20ms boundary precision).
  See `docs/plans/M4b-forced-alignment.md`.
- **M4c — Speaker profiles** (enroll voices, label across sessions).
  ~3-4hr. Doesn't fix boundaries, but "Nick said" / "Alice said" feels
  much better than `Speaker 1/2`. See `docs/plans/M4c-speaker-profiles.md`.

## M5 — Stretch
- Voice activity detection upstream of ASR (silero-vad or pyannote VAD) →
  skip silent chunks, big speed win
- Re-process command: `listener reprocess sessions/<dir>` → run batch on the
  archived `audio.wav` and overwrite transcripts
- Speaker rename in the UI: click "Speaker 2" → type "Alice" → persists to
  json + txt + vtt + srt and pushes update to all clients
- Moonshine ASR backend (lower latency for live)
- Multi-channel input (per-mic diarization bypass: each channel = one speaker)
- Optional: cloud Whisper for batch quality bake-offs
