"""Unit tests for the voiceprint sigil module.

All tests are pure / fast — no model loads.
"""
from __future__ import annotations

import re

import numpy as np

from listener.output.voiceprint import (
    PATTERNS,
    SHAPES,
    SigilSpec,
    render_svg,
    sigil_for_speaker,
    sigil_from_embedding,
)


def test_fallback_is_deterministic():
    a = sigil_from_embedding(None, fallback_seed="Speaker 1")
    b = sigil_from_embedding(None, fallback_seed="Speaker 1")
    assert a == b


def test_fallback_differs_per_seed():
    a = sigil_from_embedding(None, fallback_seed="Speaker 1")
    b = sigil_from_embedding(None, fallback_seed="Speaker 2")
    # At least one visual axis must differ — otherwise two different
    # speakers would render the identical icon.
    assert a != b


def test_embedding_is_deterministic():
    rng = np.random.default_rng(seed=42)
    e = rng.standard_normal(256).astype(np.float32)
    a = sigil_from_embedding(e)
    b = sigil_from_embedding(e)
    assert a == b


def test_embedding_independent_of_amplitude():
    """Two embeddings that point the same direction should produce the
    same sigil — only direction matters, not magnitude."""
    rng = np.random.default_rng(seed=7)
    e = rng.standard_normal(256).astype(np.float32)
    a = sigil_from_embedding(e)
    b = sigil_from_embedding(e * 12.5)
    assert a == b


def test_zero_embedding_falls_back_gracefully():
    z = np.zeros(256, dtype=np.float32)
    spec = sigil_from_embedding(z, fallback_seed="weird")
    assert isinstance(spec, SigilSpec)
    assert spec.shape in SHAPES
    assert spec.pattern in PATTERNS


def test_nan_embedding_falls_back_gracefully():
    bad = np.full(256, np.nan, dtype=np.float32)
    spec = sigil_from_embedding(bad, fallback_seed="speaker-x")
    # Should match the seeded fallback exactly.
    fb = sigil_from_embedding(None, fallback_seed="speaker-x")
    assert spec == fb


def test_visual_param_ranges():
    for seed in ("a", "b", "Speaker 99", "Nick", "X" * 50):
        s = sigil_from_embedding(None, fallback_seed=seed)
        assert 0 <= s.hue < 360
        assert 35 <= s.saturation <= 85
        assert 40 <= s.lightness <= 65
        assert s.shape in SHAPES
        assert s.pattern in PATTERNS
        assert 1 <= s.ring_count <= 4
        assert 0 <= s.rotation < 360


def test_render_svg_well_formed():
    spec = sigil_from_embedding(None, fallback_seed="Speaker 1")
    svg = render_svg(spec, size=24)
    assert svg.startswith("<svg")
    assert svg.endswith("</svg>")
    assert 'viewBox="0 0 24 24"' in svg
    # Must include hue from the spec.
    assert f"hsl({spec.hue}" in svg
    # No raw newlines (we want this to inline cleanly into HTML).
    assert "\n" not in svg


def test_render_svg_size_param():
    spec = sigil_from_embedding(None, fallback_seed="abc")
    svg32 = render_svg(spec, size=32)
    assert 'width="32"' in svg32
    assert 'height="32"' in svg32
    assert 'viewBox="0 0 32 32"' in svg32


def test_sigil_for_speaker_returns_pair():
    spec, svg = sigil_for_speaker("Speaker 3")
    assert isinstance(spec, SigilSpec)
    assert isinstance(svg, str) and svg.startswith("<svg")


def test_diverse_seeds_produce_diverse_visuals():
    """Across 20 different speaker labels, the (shape, pattern) pairs
    should not all collapse to one bucket — i.e. the projection actually
    spreads visually distinct seeds across the visual space."""
    seeds = [f"Speaker {i}" for i in range(1, 21)]
    pairs = {(sigil_from_embedding(None, fallback_seed=s).shape,
              sigil_from_embedding(None, fallback_seed=s).pattern)
             for s in seeds}
    # 6 shapes × 6 patterns = 36 cells; expect at least 8 distinct ones
    # for 20 seeds (no pigeonhole guarantee but very likely on a good RNG).
    assert len(pairs) >= 8, f"only {len(pairs)} distinct (shape,pattern) pairs"


def test_svg_no_unsubstituted_placeholders():
    spec = sigil_from_embedding(None, fallback_seed="Speaker 1")
    svg = render_svg(spec)
    # Cheap check for python-format leftovers.
    assert not re.search(r"\{[a-z_]+\}", svg), svg
