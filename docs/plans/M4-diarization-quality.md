# M4 — Diarization Quality

**Problem statement.** After M3 the live UI works well and the saved
transcripts have correct speaker labels — but at every speaker turn change,
the boundary leaks by 100–200ms. Concretely: the last 1–3 words a speaker
says often end up tagged as the next speaker (and the first 1–2 words of the
new speaker sometimes end up tagged as the previous one).

This document explains *why* this happens and lays out three focused
sub-plans to fix it. Each sub-plan is self-contained and can be executed in
its own context.

## Why boundaries leak today

Three independent sources of error stack up at every transition:

1. **Whisper word timestamps are imprecise.** whisper.cpp infers per-word
   times from cross-attention, not by aligning to the audio. Typical error:
   ±100–200ms; occasionally several hundred ms on the first/last word of a
   segment.
2. **pyannote turn boundaries are imprecise.** segmentation-3.0 is good but
   has theoretical resolution ~10ms and practical error ~100ms at boundaries
   (especially when speakers overlap or there's no real silence between
   them).
3. **The aligner uses word midpoints.** `pipeline/align.py` assigns each
   word to whichever turn its midpoint falls inside. With ±200ms uncertainty
   on each side, words within ~200ms of a true boundary are essentially
   assigned by coin flip.

These errors compound. A word with a +150ms timestamp error, against a turn
boundary with a -100ms error, lands 250ms inside the wrong turn.

## What helps

| Tactic | Fixes which source | Effort | Impact |
|---|---|---|---|
| **M4a** snap-to-silence + min-turn smoothing | aligner heuristics over (1)+(2) | ~1hr | Modest |
| **M4b** forced alignment (wav2vec2 second pass) | (1) — word timestamps | ~3hr | **Big** |
| **M4c** speaker profiles | improves cluster→name labeling | ~3-4hr | Doesn't fix boundaries; quality-of-life upgrade |

## Recommended order

1. **M4a first.** Cheap, no new models, modest improvement. Worth doing
   even if M4b is also planned because some of the heuristics (silence
   snapping) compound nicely with better word timestamps.
2. **M4b next.** This is the single biggest quality lever available
   without retraining anything. Brings word timestamp precision from
   ±200ms to ±20ms. Most of the remaining boundary errors disappear.
3. **M4c whenever you want it** (it's a separate quality-of-life feature,
   not a boundary fix). Lets the UI show "Nick" and "Alice" instead of
   `Speaker 1/2`.

## Common context for all three sub-plans

### Active conventions
- Models live in `./models/`; never download at runtime.
- All audio mono float32 @ 16 kHz; times in seconds session-relative.
- Speaker labels normalized to `Speaker N` in stored Transcripts (see
  `pipeline/align.py:normalize_speaker_labels`).
- Color palette duplicated in `output/colors.py` and `static/app.js`.
- Long-running work uses `nohup … & disown`, polled separately
  (see `~/ActiveProjects/AGENTS.md` R1).

### Files most likely to change
- `src/listener/pipeline/align.py` — alignment + label normalization
- `src/listener/pipeline/batch.py` — batch end-to-end
- `src/listener/pipeline/live.py` — `_post_diarize()` (called from `stop()`)
- `src/listener/diarize/batch.py` — `BatchDiarizer.diarize()`
- `tests/test_align.py` — invariants live here

### Test fixture
`tests/fixtures/two_speakers.wav` — synthetic 16s clip of Samantha + Daniel
alternating. Marked `@pytest.mark.slow`. Use it for end-to-end checks; the
alignment unit tests in `test_align.py` cover the algorithmic parts without
needing the fixture.

### How to validate quality changes
1. Record a fresh session via the UI with two distinct speakers exchanging
   short sentences (5-10 second turns). Save to `tests/fixtures/`.
2. Manually mark "ground truth" boundaries by listening with Audacity (just
   the moment-of-handoff timestamps are enough — don't need exact words).
3. Compare boundary-time error and speaker-label-flip rate before/after
   each change.

## Out of scope

- VAD upstream of ASR (M5 — separate optimization, doesn't affect quality)
- ASR model swaps (independent axis; Whisper large-v3 is already best)
- Streaming diarization quality (we deferred diarization to stop entirely
  in M3 — `--live-diarize` is the legacy path and not the focus of M4)
