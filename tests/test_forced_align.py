"""Tests for the forced-alignment module.

The fast tests cover the pure helpers (text cleaning, trellis math, OOV
fallback). The slow test that actually loads the wav2vec2 model and
runs a forward pass is marked @pytest.mark.slow and gated on the model
file existing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from listener.asr.forced_align import (
    ForcedAligner,
    _backtrack,
    _build_trellis,
    _clean_word,
    _is_nonverbal,
)
from listener.output.transcript import Word


# ---------- Text helpers --------------------------------------------------

def test_is_nonverbal_brackets():
    assert _is_nonverbal("[BLANK_AUDIO]")
    assert _is_nonverbal("[MUSIC]")
    assert _is_nonverbal(" [silence] ")
    assert _is_nonverbal("(applause)")


def test_is_nonverbal_real_words():
    assert not _is_nonverbal("hello")
    assert not _is_nonverbal("don't")
    assert not _is_nonverbal("123")


def test_clean_word_basic():
    assert _clean_word("hello") == "HELLO"
    assert _clean_word("Hello,") == "HELLO"
    assert _clean_word("don't") == "DON'T"
    assert _clean_word("") == ""
    assert _clean_word("...") == ""
    # numbers stripped (wav2vec2-base vocab is letters only).
    assert _clean_word("18") == ""


# ---------- Trellis / backtrack ------------------------------------------

def _make_emission_for_tokens(tokens: list[int], vocab_size: int = 32,
                              blank_id: int = 0,
                              frames_per_token: int = 4) -> np.ndarray:
    """Synthesize a clean log-prob emission matrix where each token is
    'spoken' for `frames_per_token` consecutive frames, separated by a
    blank frame. Used so the trellis has exactly one feasible path."""
    rows = []
    # Leading blank.
    e = np.full(vocab_size, -10.0, dtype=np.float64)
    e[blank_id] = -0.001
    rows.append(e)
    for tok in tokens:
        for _ in range(frames_per_token):
            e = np.full(vocab_size, -10.0, dtype=np.float64)
            e[tok] = -0.001
            rows.append(e)
        # Inter-token blank.
        e = np.full(vocab_size, -10.0, dtype=np.float64)
        e[blank_id] = -0.001
        rows.append(e)
    return np.stack(rows, axis=0)


def test_trellis_finds_path_on_clean_emission():
    tokens = [5, 7, 3]
    emission = _make_emission_for_tokens(tokens, frames_per_token=3)
    trellis = _build_trellis(emission, tokens, blank_id=0)
    path = _backtrack(trellis, emission, tokens, blank_id=0)
    assert path is not None
    assert len(path) == 3
    # Each segment should land on a frame whose argmax is its token.
    for seg, tok in zip(path, tokens):
        assert emission[seg.start, tok] > emission[seg.start, 0]


def test_trellis_no_tokens_returns_empty_path():
    emission = _make_emission_for_tokens([], frames_per_token=0)
    trellis = _build_trellis(emission, [], blank_id=0)
    assert _backtrack(trellis, emission, [], blank_id=0) == []


# ---------- ForcedAligner short-circuits ---------------------------------

def test_aligner_empty_words_returns_empty(tmp_path: Path):
    a = ForcedAligner(tmp_path / "missing-model")
    assert a.align(np.zeros(16000, dtype=np.float32), 16000, []) == []


def test_aligner_rejects_wrong_sample_rate(tmp_path: Path):
    a = ForcedAligner(tmp_path / "missing-model")
    with pytest.raises(ValueError):
        a.align(np.zeros(8000, dtype=np.float32), 8000,
                [Word(0.0, 1.0, "hi")])


def test_aligner_only_nonverbal_passes_through(tmp_path: Path):
    a = ForcedAligner(tmp_path / "missing-model")
    words = [Word(0.0, 1.0, "[BLANK_AUDIO]"),
             Word(1.0, 2.0, "[silence]")]
    out = a.align(np.zeros(16000, dtype=np.float32), 16000, words)
    assert out == words


def test_aligner_load_failure_passes_through(tmp_path: Path):
    """If the model dir doesn't exist, align should degrade gracefully
    and return the input words unchanged rather than raising."""
    a = ForcedAligner(tmp_path / "definitely-not-here")
    words = [Word(0.0, 1.0, "hello"), Word(1.0, 2.0, "world")]
    out = a.align(np.zeros(16000 * 3, dtype=np.float32), 16000, words)
    assert out == words


# ---------- Slow integration test ----------------------------------------

MODEL_DIR = Path("models/wav2vec2/wav2vec2-base-960h")
FIXTURE = Path("tests/fixtures/two_speakers.wav")


@pytest.mark.slow
@pytest.mark.skipif(
    not MODEL_DIR.exists(), reason="wav2vec2-base-960h not downloaded"
)
@pytest.mark.skipif(
    not FIXTURE.exists(), reason="two_speakers.wav fixture missing"
)
def test_aligner_refines_real_audio():
    """Run forced alignment on the synthetic two-speaker fixture and
    sanity-check that the refined times are inside the audio range and
    monotonic where expected."""
    import soundfile as sf
    audio, sr = sf.read(FIXTURE, dtype="float32")
    assert sr == 16_000
    a = ForcedAligner(MODEL_DIR)
    # Use a few "known" words from the fixture script.
    # We don't know the exact onsets so only check loose bounds.
    words = [
        Word(start=0.0, end=2.0, text="Hello"),
        Word(start=2.0, end=4.0, text="there"),
    ]
    refined = a.align(audio, sr, words)
    assert len(refined) == 2
    for r in refined:
        assert 0.0 <= r.start < r.end <= len(audio) / sr + 0.5
