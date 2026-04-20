"""Stitch diarization turns × ASR words → Segments.

Each ASR Word has a timestamp. Each diarization turn has (start, end, speaker).
For each word, find the speaker whose turn most overlaps the word's interval,
then group consecutive words sharing a speaker into a Segment.

M4a additions:
  * ``smooth_turns`` — drops segmentation glitches and merges fragmented
    same-speaker runs before alignment.
  * ``snap_boundaries_to_silence`` — moves speaker flips into the nearest
    real silence gap, so whisper's ±200 ms word timestamps stop tagging
    the last word of speaker A as belonging to speaker B.
"""
from __future__ import annotations

from ..output.transcript import Segment, Word

# Module-level defaults; callers (batch / live pipelines) override from
# Settings. Kept here so unit tests and ad-hoc callers don't need a Settings
# instance just to call align().
DEFAULT_MIN_TURN_SECONDS = 0.30
DEFAULT_MERGE_GAP_SECONDS = 1.0
DEFAULT_SNAP_GAP_SECONDS = 0.20
DEFAULT_SNAP_WINDOW_SECONDS = 0.40


def _speaker_for_word(word: Word, turns: list[tuple[float, float, str]]) -> str:
    """Pick the speaker turn with maximum overlap with [word.start, word.end].

    Tiebreak when no turn overlaps (e.g. zero-duration words at turn boundaries,
    or whisper words that fall in pyannote silence gaps): pick the turn whose
    midpoint is closest to the word's midpoint. Only returns "Speaker ?" if
    `turns` is empty.
    """
    if not turns:
        return "Speaker ?"

    best_overlap = 0.0
    best_speaker: str | None = None
    for ts, te, spk in turns:
        overlap = min(te, word.end) - max(ts, word.start)
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = spk
    if best_speaker is not None:
        return best_speaker

    # No positive overlap — fall back to nearest turn by midpoint distance.
    word_mid = (word.start + word.end) / 2.0
    best_dist = float("inf")
    nearest = turns[0][2]
    for ts, te, spk in turns:
        turn_mid = (ts + te) / 2.0
        dist = abs(turn_mid - word_mid)
        if dist < best_dist:
            best_dist = dist
            nearest = spk
    return nearest


def smooth_turns(
    turns: list[tuple[float, float, str]],
    min_turn_seconds: float = DEFAULT_MIN_TURN_SECONDS,
    merge_gap_seconds: float = DEFAULT_MERGE_GAP_SECONDS,
) -> list[tuple[float, float, str]]:
    """Clean up pyannote turns before alignment.

    Two passes, in order:
      1. Drop turns shorter than ``min_turn_seconds`` — these are usually
         segmentation glitches (a breath / filler getting its own track).
         The aligner then assigns the orphan time to a surrounding turn.
      2. Merge consecutive same-speaker turns separated by a gap smaller
         than ``merge_gap_seconds``. Collapses fragmented diarization and
         reduces the number of boundary decisions.

    Input ``turns`` may be unsorted and may overlap; output is sorted by
    ``start`` and same-speaker neighbours are merged.
    """
    # Sort first so "consecutive" is well-defined.
    sorted_turns = sorted(turns, key=lambda t: t[0])

    # Pass 1: drop short turns.
    kept = [t for t in sorted_turns if (t[1] - t[0]) >= min_turn_seconds]
    if not kept:
        return []

    # Pass 2: merge same-speaker neighbours within merge_gap_seconds.
    merged: list[tuple[float, float, str]] = [kept[0]]
    for ts, te, spk in kept[1:]:
        prev_ts, prev_te, prev_spk = merged[-1]
        gap = ts - prev_te
        if spk == prev_spk and gap < merge_gap_seconds:
            merged[-1] = (prev_ts, max(prev_te, te), prev_spk)
        else:
            merged.append((ts, te, spk))
    return merged


def snap_boundaries_to_silence(
    word_speakers: list[tuple[Word, str]],
    snap_gap_seconds: float = DEFAULT_SNAP_GAP_SECONDS,
    snap_window_seconds: float = DEFAULT_SNAP_WINDOW_SECONDS,
) -> list[tuple[Word, str]]:
    """Move each speaker flip into the nearest real silence gap, when one exists.

    For each consecutive pair (w_i, w_{i+1}) where the speaker label flips:
      * If the gap between them is already >= ``snap_gap_seconds`` the
        boundary is plausibly real — leave it alone.
      * Otherwise look for the largest inter-word gap within
        ``snap_window_seconds`` on either side. If that gap is bigger than
        the original, move the flip there: every word strictly between the
        original flip and the new flip is relabelled so that the run on
        each side of the chosen gap is contiguous.

    The function returns a new list; the original is not mutated.
    """
    n = len(word_speakers)
    if n < 2:
        return list(word_speakers)

    # Work on a mutable copy of just the labels.
    labels = [spk for _, spk in word_speakers]
    words = [w for w, _ in word_speakers]

    # Find indices i where labels[i] != labels[i+1] (the "flip" lives
    # between word i and i+1). We iterate over the *original* flip set;
    # when we move a flip we update labels in place but don't revisit
    # already-processed positions to keep behaviour deterministic.
    i = 0
    while i < n - 1:
        if labels[i] == labels[i + 1]:
            i += 1
            continue

        gap_here = words[i + 1].start - words[i].end
        if gap_here >= snap_gap_seconds:
            i += 1
            continue

        # Search neighbourhood for a bigger silence.
        flip_time = (words[i].end + words[i + 1].start) / 2.0
        lo = i
        while lo > 0 and (flip_time - words[lo - 1].end) <= snap_window_seconds:
            lo -= 1
        hi = i + 1
        while hi < n - 1 and (words[hi + 1].start - flip_time) <= snap_window_seconds:
            hi += 1

        # Find the largest inter-word gap in [lo, hi-1] (gap j is between
        # words[j] and words[j+1]). Require the candidate to be a *real*
        # silence (>= snap_gap_seconds) and meaningfully larger than the
        # original gap — otherwise floating-point noise on uniform spacing
        # would shuffle boundaries around at random.
        best_j = i
        best_gap = gap_here
        eps = 1e-6
        for j in range(lo, hi):
            g = words[j + 1].start - words[j].end
            if g >= snap_gap_seconds and g > best_gap + eps:
                best_gap = g
                best_j = j

        if best_j == i:
            i += 1
            continue

        # Snap: relabel words between the old flip and the new flip so that
        # one side of the new boundary is uniformly the "before" speaker and
        # the other is uniformly the "after" speaker.
        before = labels[i]
        after = labels[i + 1]
        if best_j < i:
            # Flip moved earlier → words (best_j+1 .. i) become `after`.
            for k in range(best_j + 1, i + 1):
                labels[k] = after
        else:  # best_j > i
            # Flip moved later → words (i+1 .. best_j) become `before`.
            for k in range(i + 1, best_j + 1):
                labels[k] = before

        # Continue past the new flip position.
        i = best_j + 1

    return list(zip(words, labels, strict=True))


def align(
    words: list[Word],
    turns: list[tuple[float, float, str]],
    snap_gap_seconds: float = DEFAULT_SNAP_GAP_SECONDS,
    snap_window_seconds: float = DEFAULT_SNAP_WINDOW_SECONDS,
) -> list[Segment]:
    """Group ASR words into per-speaker segments using diarization turns.

    Words are assumed sorted by start time. Turns may overlap; we pick the
    one with maximum overlap per word. After per-word labels are assigned
    we ``snap_boundaries_to_silence`` so flips land in real pauses, then
    group consecutive same-speaker words into Segments.

    The caller is expected to have already run ``smooth_turns`` on ``turns``
    (the batch and live pipelines do so via their Settings).
    """
    if not words:
        return []

    word_speakers = [(w, _speaker_for_word(w, turns)) for w in words]
    word_speakers = snap_boundaries_to_silence(
        word_speakers,
        snap_gap_seconds=snap_gap_seconds,
        snap_window_seconds=snap_window_seconds,
    )
    return _group_into_segments(word_speakers)


def _group_into_segments(word_speakers: list[tuple[Word, str]]) -> list[Segment]:
    if not word_speakers:
        return []
    segments: list[Segment] = []
    cur_speaker = word_speakers[0][1]
    cur_words: list[Word] = [word_speakers[0][0]]
    for w, spk in word_speakers[1:]:
        if spk == cur_speaker:
            cur_words.append(w)
        else:
            segments.append(_seg_from_words(cur_speaker, cur_words))
            cur_speaker = spk
            cur_words = [w]
    segments.append(_seg_from_words(cur_speaker, cur_words))
    return segments


def _seg_from_words(speaker: str, words: list[Word]) -> Segment:
    text = " ".join(w.text.strip() for w in words if w.text.strip())
    return Segment(
        start=words[0].start,
        end=words[-1].end,
        speaker=speaker,
        text=text,
        words=list(words),
    )


def normalize_speaker_labels(turns: list[tuple[float, float, str]]
                             ) -> list[tuple[float, float, str]]:
    """Renumber raw labels (e.g. SPEAKER_00) → 'Speaker 1', in order of first appearance."""
    mapping: dict[str, str] = {}
    out = []
    for ts, te, raw in turns:
        if raw not in mapping:
            mapping[raw] = f"Speaker {len(mapping) + 1}"
        out.append((ts, te, mapping[raw]))
    return out
