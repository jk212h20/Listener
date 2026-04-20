"""Fast tests for the speaker-embedding helpers (no model loads)."""
from __future__ import annotations

import numpy as np

from listener.diarize.embeddings import (
    _concat_ranges,
    _l2_normalize,
    cosine_similarity,
)


def test_concat_ranges_basic():
    sr = 16_000
    audio = np.arange(sr * 4, dtype=np.float32)  # 4s of ramp
    out = _concat_ranges(audio, sr, [(0.0, 0.5), (1.0, 1.5)])
    assert out.shape[0] == int(0.5 * sr) * 2
    # First chunk should start at sample 0; second at sample 16000.
    assert out[0] == 0
    assert out[int(0.5 * sr)] == sr  # first sample of the 1.0s range


def test_concat_ranges_clamps_to_audio_length():
    sr = 16_000
    audio = np.zeros(sr, dtype=np.float32)
    out = _concat_ranges(audio, sr, [(0.0, 5.0)])  # request 5s; only 1s exists
    assert out.shape[0] == sr


def test_concat_ranges_empty():
    sr = 16_000
    audio = np.zeros(sr, dtype=np.float32)
    assert _concat_ranges(audio, sr, []).shape[0] == 0
    # Inverted/zero-length ranges produce empty too.
    assert _concat_ranges(audio, sr, [(1.0, 0.5)]).shape[0] == 0


def test_l2_normalize_unit_length():
    v = np.array([3.0, 4.0], dtype=np.float32)
    n = _l2_normalize(v)
    assert np.isclose(np.linalg.norm(n), 1.0, atol=1e-6)


def test_l2_normalize_zero_vector_safe():
    v = np.zeros(8, dtype=np.float32)
    n = _l2_normalize(v)
    # Should not blow up; result is still all zeros.
    assert np.all(n == 0)


def test_cosine_similarity_self_is_one():
    rng = np.random.default_rng(seed=0)
    v = rng.standard_normal(64).astype(np.float32)
    assert np.isclose(cosine_similarity(v, v), 1.0, atol=1e-5)


def test_cosine_similarity_opposite_is_minus_one():
    rng = np.random.default_rng(seed=0)
    v = rng.standard_normal(64).astype(np.float32)
    assert np.isclose(cosine_similarity(v, -v), -1.0, atol=1e-5)


def test_cosine_similarity_orthogonal_is_zero():
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert abs(cosine_similarity(a, b)) < 1e-6


def test_cosine_similarity_empty_safe():
    assert cosine_similarity(np.zeros(0), np.zeros(0)) == 0.0
