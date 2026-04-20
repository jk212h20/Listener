# M4a — Quick boundary wins (no new models)

**Goal**: tighten speaker turn boundaries by post-processing the
diarization + alignment output. ~1 hour. No new model downloads, no new
dependencies.

Read `docs/plans/M4-diarization-quality.md` first for context.

## Two changes

### 1. Smooth pyannote turns before alignment

Pyannote produces a stream of `(start, end, raw_label)` tuples. Before
handing them to the aligner, apply two passes:

**a. Drop tiny turns.** Any turn shorter than `min_turn_seconds` (default
**0.30s**) is dropped. These are usually segmentation glitches (a short
breath or filler word getting its own "turn"). The aligner then assigns
those orphan-time words to the surrounding speaker.

**b. Merge same-speaker turns separated by short gaps.** If two consecutive
turns have the same speaker label and the gap between them is less than
`merge_gap_seconds` (default **1.0s**), merge them into one turn. This
collapses fragmented diarization and reduces the number of boundary
decisions the aligner has to make.

These both run in `pipeline/align.py` as a new helper:

```python
def smooth_turns(
    turns: list[tuple[float, float, str]],
    min_turn_seconds: float = 0.30,
    merge_gap_seconds: float = 1.0,
) -> list[tuple[float, float, str]]:
    ...
```

Call it from:
- `pipeline/batch.py:run_batch()` — right after `normalize_speaker_labels`.
- `pipeline/live.py:stop()` — in the final-pass alignment block, right
  after `normalize_speaker_labels`.
- `pipeline/live.py:_run_asr_job()` — the live alignment also uses turns;
  apply smoothing here too so live segments are less fragmented.

### 2. Snap word→speaker decisions to silence gaps

Currently `_speaker_for_word` picks the turn with maximum overlap (with
nearest-midpoint fallback). Add a third pass *after* per-word labels are
assigned but *before* segments are built:

For each pair of consecutive words `(w_i, w_{i+1})` where the speaker label
flips:
- Look at the **silence gap** `g = w_{i+1}.start - w_i.end`.
- If `g >= snap_gap_seconds` (default **0.20s**), the boundary is "real" —
  leave it alone.
- If `g < snap_gap_seconds`, the boundary might be a misalignment artifact.
  Look back/forward up to `snap_window_seconds` (default **0.40s**) for the
  *largest* silence gap in that neighbourhood, and snap the boundary to
  the word adjacent to it. Concretely: if any pair `(w_j, w_{j+1})` in that
  window has a larger gap than `g`, move the speaker flip to that pair
  instead (relabelling words between the original flip and the new flip
  back to whichever speaker dominates the larger neighbourhood).

This implements the intuition: humans pause briefly between sentences;
those pauses are where speaker handoffs really happen, not in the middle
of someone's syllable.

Skeleton in `pipeline/align.py`:

```python
def snap_boundaries_to_silence(
    word_speakers: list[tuple[Word, str]],
    snap_gap_seconds: float = 0.20,
    snap_window_seconds: float = 0.40,
) -> list[tuple[Word, str]]:
    """Adjust speaker labels so boundaries land in silence gaps when possible.

    Returns a new list with potentially-relabelled (Word, speaker) pairs.
    """
    ...
```

Then refactor `align()`:

```python
def align(words, turns) -> list[Segment]:
    if not words: return []
    word_speakers = [(w, _speaker_for_word(w, turns)) for w in words]
    word_speakers = snap_boundaries_to_silence(word_speakers)
    return _group_into_segments(word_speakers)
```

Where `_group_into_segments` is the existing same-speaker-run grouping
extracted from the current `align()`.

## Tests

Add to `tests/test_align.py`:

1. `test_smooth_turns_drops_short` — turns shorter than `min_turn_seconds`
   are removed.
2. `test_smooth_turns_merges_close_same_speaker` — `[(0,1,"A"), (1.5,3,"A")]`
   with `merge_gap_seconds=1.0` becomes `[(0,3,"A")]`.
3. `test_smooth_turns_preserves_different_speakers` — `[(0,1,"A"), (1.2,3,"B")]`
   stays as two turns regardless of gap.
4. `test_snap_boundary_to_silence_moves_flip` — three words from "A" then
   three words from "B" with the labels initially flipped at index 4 but a
   clear silence gap at index 3-4 → snap moves the flip to the gap.
5. `test_snap_boundary_no_silence_keeps_flip` — fast back-and-forth with
   no silence anywhere → snap is a no-op.
6. `test_snap_boundary_zero_words` — empty list, single word, all-same-speaker.

Run: `.venv/bin/python -m pytest -q -m "not slow" tests/test_align.py`

## Validation against fixture

After the unit tests pass:
1. Re-process `tests/fixtures/two_speakers.wav` via `listener transcribe`
   and inspect the diff between the previous transcript.txt and the new
   one. Boundaries should be cleaner; total speaker-flip count should be
   smaller (the synthetic fixture has exactly N flips by construction).
2. Manually re-run the most-recent real session
   (`sessions/2026-04-19_164752/audio.wav`) via `listener transcribe`.
   Compare segment boundaries against the version saved by the live
   pipeline. Should see fewer "wrong-speaker last word" cases.

## Configuration knobs

Add these to `Settings` in `config.py`:

```python
align_min_turn_seconds: float = 0.30
align_merge_gap_seconds: float = 1.0
align_snap_gap_seconds: float = 0.20
align_snap_window_seconds: float = 0.40
```

So they can be tuned without code changes.

## Out of scope for M4a

- Anything that requires loading additional models — that's M4b.
- Changes to whisper.cpp's word timestamp generation — also M4b territory.
- Changes to pyannote pipeline parameters — leave defaults unless the
  smoothing alone proves insufficient.
- UI: nothing to change. The improvement is invisible-but-felt.

## Definition of done

- [ ] `smooth_turns()` and `snap_boundaries_to_silence()` implemented in
      `pipeline/align.py` with defaults via `Settings`.
- [ ] Wired into `pipeline/batch.py`, `pipeline/live.py`'s post-stop and
      live alignment paths.
- [ ] All new tests pass; existing tests still pass.
- [ ] Manual re-process of one real session shows visibly cleaner
      boundaries vs. the saved live transcript.
