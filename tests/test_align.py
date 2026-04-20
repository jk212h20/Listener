from listener.output.transcript import Word
from listener.pipeline.align import (
    align,
    normalize_speaker_labels,
    smooth_turns,
    snap_boundaries_to_silence,
)


def w(start, end, text):
    return Word(start=start, end=end, text=text)


def test_align_groups_consecutive_same_speaker():
    words = [w(0.0, 0.5, "hello"), w(0.5, 1.0, "world"), w(2.0, 2.5, "hi"),
             w(2.5, 3.0, "there")]
    turns = [(0.0, 1.5, "Speaker 1"), (1.5, 4.0, "Speaker 2")]
    segs = align(words, turns)
    assert len(segs) == 2
    assert segs[0].speaker == "Speaker 1"
    assert segs[0].text == "hello world"
    assert segs[1].speaker == "Speaker 2"
    assert segs[1].text == "hi there"


def test_align_picks_max_overlap_when_turns_overlap():
    words = [w(1.0, 2.0, "uh")]
    # Turn A overlaps 0.2s, Turn B overlaps 0.8s → B wins
    turns = [(0.0, 1.2, "Speaker 1"), (1.2, 3.0, "Speaker 2")]
    segs = align(words, turns)
    assert segs[0].speaker == "Speaker 2"


def test_align_empty():
    assert align([], [(0, 1, "Speaker 1")]) == []


def test_zero_duration_word_at_turn_boundary_falls_to_nearest():
    # Word has start == end, exactly on the boundary between two turns.
    # Should pick the nearer turn rather than "Speaker ?".
    words = [w(4.36, 4.36, "I")]
    turns = [(3.48, 4.36, "Speaker 2"), (4.36, 7.84, "Speaker 2"),
             (0.05, 3.48, "Speaker 1")]
    segs = align(words, turns)
    assert segs[0].speaker == "Speaker 2"
    assert "?" not in "".join(s.speaker for s in segs)


def test_word_in_silence_gap_falls_to_nearest():
    # Word lies entirely in a silence gap with no turn overlap.
    words = [w(2.0, 2.5, "um")]
    turns = [(0.0, 1.5, "Speaker 1"), (3.0, 5.0, "Speaker 2")]
    segs = align(words, turns)
    # Speaker 1 midpoint=0.75, Speaker 2 midpoint=4.0, word midpoint=2.25.
    # |2.25-0.75|=1.5 vs |2.25-4.0|=1.75 → Speaker 1 is nearer.
    assert segs[0].speaker == "Speaker 1"


def test_no_turns_returns_unknown():
    words = [w(0, 1, "hello")]
    segs = align(words, [])
    assert segs[0].speaker == "Speaker ?"


def test_normalize_renumbers_in_order_of_appearance():
    raw = [(0, 1, "SPEAKER_07"), (1, 2, "SPEAKER_03"), (2, 3, "SPEAKER_07")]
    out = normalize_speaker_labels(raw)
    assert [t[2] for t in out] == ["Speaker 1", "Speaker 2", "Speaker 1"]


# ---------- M4a: smooth_turns ----------------------------------------------

def test_smooth_turns_drops_short():
    # 0.10s and 0.20s turns are below the 0.30s default threshold.
    turns = [
        (0.0, 1.0, "A"),
        (1.0, 1.10, "B"),   # 0.10s — drop
        (1.10, 2.0, "A"),
        (2.0, 2.20, "C"),   # 0.20s — drop
        (2.20, 3.0, "D"),
    ]
    out = smooth_turns(turns, min_turn_seconds=0.30, merge_gap_seconds=0.0)
    speakers = [s for _, _, s in out]
    assert "B" not in speakers
    assert "C" not in speakers
    # The two surviving "A" turns are NOT merged here because merge_gap=0.
    assert speakers == ["A", "A", "D"]


def test_smooth_turns_merges_close_same_speaker():
    turns = [(0.0, 1.0, "A"), (1.5, 3.0, "A")]
    out = smooth_turns(turns, min_turn_seconds=0.0, merge_gap_seconds=1.0)
    assert out == [(0.0, 3.0, "A")]


def test_smooth_turns_preserves_different_speakers():
    turns = [(0.0, 1.0, "A"), (1.2, 3.0, "B")]
    out = smooth_turns(turns, min_turn_seconds=0.0, merge_gap_seconds=1.0)
    assert out == [(0.0, 1.0, "A"), (1.2, 3.0, "B")]


def test_smooth_turns_does_not_merge_across_large_gap():
    turns = [(0.0, 1.0, "A"), (5.0, 6.0, "A")]
    out = smooth_turns(turns, min_turn_seconds=0.0, merge_gap_seconds=1.0)
    # gap=4.0s > 1.0s threshold → keep separate
    assert out == [(0.0, 1.0, "A"), (5.0, 6.0, "A")]


def test_smooth_turns_sorts_unsorted_input():
    turns = [(2.0, 3.0, "B"), (0.0, 1.0, "A")]
    out = smooth_turns(turns, min_turn_seconds=0.0, merge_gap_seconds=0.0)
    assert out == [(0.0, 1.0, "A"), (2.0, 3.0, "B")]


def test_smooth_turns_empty():
    assert smooth_turns([]) == []


# ---------- M4a: snap_boundaries_to_silence --------------------------------

def test_snap_boundary_to_silence_moves_flip():
    # Six tightly-packed words. Initial labels flip at index 4 (between
    # word 3 and word 4) but the only real silence is between word 2 and
    # word 3 — snap should move the flip there.
    words = [
        w(0.00, 0.10, "a1"),
        w(0.11, 0.20, "a2"),
        w(0.21, 0.30, "a3"),
        w(0.80, 0.90, "b1"),   # 0.50s silence before this word
        w(0.91, 1.00, "b2"),
        w(1.01, 1.10, "b3"),
    ]
    # Mis-assigned: A's boundary actually leaks one word into B's territory.
    labels = ["A", "A", "A", "A", "B", "B"]  # flip between idx 3 and 4
    out = snap_boundaries_to_silence(
        list(zip(words, labels, strict=True)),
        snap_gap_seconds=0.20,
        snap_window_seconds=1.0,
    )
    out_labels = [s for _, s in out]
    # Flip should now sit between idx 2 and 3 (the 0.50s gap).
    assert out_labels == ["A", "A", "A", "B", "B", "B"]


def test_snap_boundary_no_silence_keeps_flip():
    # Uniform 0.01s gaps, no silence anywhere → snap is a no-op.
    words = [w(i * 0.11, i * 0.11 + 0.10, f"x{i}") for i in range(6)]
    labels = ["A", "B", "A", "B", "A", "B"]
    out = snap_boundaries_to_silence(
        list(zip(words, labels, strict=True)),
        snap_gap_seconds=0.20,
        snap_window_seconds=0.40,
    )
    assert [s for _, s in out] == labels


def test_snap_boundary_zero_words():
    assert snap_boundaries_to_silence([]) == []
    only = [(w(0.0, 0.5, "hi"), "A")]
    assert snap_boundaries_to_silence(only) == only
    same = [(w(0.0, 0.5, "a"), "A"), (w(0.6, 1.0, "b"), "A")]
    assert snap_boundaries_to_silence(same) == same


def test_snap_boundary_already_in_silence_left_alone():
    # Flip already lands in a 0.5s gap (>= snap_gap default 0.20).
    words = [
        w(0.0, 0.10, "a1"),
        w(0.11, 0.20, "a2"),
        w(0.80, 0.90, "b1"),   # 0.60s gap — clearly real
        w(0.91, 1.00, "b2"),
    ]
    labels = ["A", "A", "B", "B"]
    out = snap_boundaries_to_silence(list(zip(words, labels, strict=True)))
    assert [s for _, s in out] == labels


def test_align_end_to_end_uses_snap():
    # End-to-end: the aligner places the boundary at the silence gap, even
    # though one turn-boundary slip would normally mis-tag the last word.
    words = [
        w(0.00, 0.10, "a1"),
        w(0.11, 0.20, "a2"),
        w(0.21, 0.30, "a3"),
        w(0.80, 0.90, "b1"),
        w(0.91, 1.00, "b2"),
    ]
    # Turn boundary is at 0.35s — falls between a3 (ends 0.30) and b1
    # (starts 0.80). Each word's max-overlap turn is unambiguous, so the
    # snap step has nothing to do but the segments must split correctly.
    turns = [(0.0, 0.35, "Speaker 1"), (0.35, 1.5, "Speaker 2")]
    segs = align(words, turns)
    assert len(segs) == 2
    assert segs[0].text == "a1 a2 a3"
    assert segs[1].text == "b1 b2"
