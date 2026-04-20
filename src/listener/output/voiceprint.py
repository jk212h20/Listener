"""Voiceprint sigils: deterministic visual fingerprints from speaker embeddings.

The diarizer (pyannote/wespeaker) produces a 256-d embedding per speaker.
We project a few dimensions of it into visual parameters (hue, shape,
inner pattern, ring count) to render an inline SVG icon. Same speaker →
same sigil. Two voices that genuinely sound similar → visually similar
sigils. New unknown voice → automatic distinct sigil, no user action.

Phase 1 (this file): purely deterministic. If no real embedding is
available we fall back to a hash of the speaker label, so the UI works
even before embeddings are wired into the pipeline.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass

import numpy as np

# 12 base hues spaced around the wheel — chosen for good separation on
# both light and dark backgrounds.
SHAPES = ("circle", "hexagon", "triangle", "square", "diamond", "blob")
PATTERNS = ("solid", "ring", "dot", "rings2", "rings3", "cross")


@dataclass(slots=True, frozen=True)
class SigilSpec:
    """Visual parameters derived from a voice embedding.

    All fields are stable across processes for the same input.
    """
    hue: int                 # 0..359
    saturation: int          # 35..85
    lightness: int           # 40..65
    shape: str               # one of SHAPES
    pattern: str             # one of PATTERNS
    ring_count: int          # 1..4
    rotation: int            # 0..359, applied to inner pattern

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Embedding → SigilSpec
# ---------------------------------------------------------------------------

def _hash_to_floats(seed: str, n: int) -> list[float]:
    """Deterministic [0,1) floats from a string seed. Used as the fallback
    when no real embedding is available."""
    out: list[float] = []
    counter = 0
    while len(out) < n:
        h = hashlib.sha256(f"{seed}|{counter}".encode()).digest()
        for i in range(0, len(h), 4):
            if len(out) >= n:
                break
            chunk = int.from_bytes(h[i:i + 4], "big")
            out.append(chunk / 0xFFFFFFFF)
        counter += 1
    return out


def _embedding_features(embedding: np.ndarray) -> list[float]:
    """Project a high-dim embedding to ~7 stable scalar features in [0,1].

    Uses fixed pseudo-random projections (seeded by feature index) so
    the same embedding always lands on the same features regardless of
    process. We don't use real PCA — that would require a fitted model
    and would change as the profile store grew.
    """
    if embedding.ndim != 1:
        embedding = embedding.flatten()
    # L2 normalize so amplitude doesn't dominate.
    norm = float(np.linalg.norm(embedding))
    if norm < 1e-9:
        return _hash_to_floats("zero-embedding", 7)
    e = embedding / norm

    feats: list[float] = []
    rng = np.random.default_rng(seed=0xC0FFEE)
    proj = rng.standard_normal((7, e.shape[0])).astype(np.float32)
    # Each feature = sigmoid(projection · embedding) so it sits in (0, 1).
    raw = proj @ e
    for r in raw:
        feats.append(float(1.0 / (1.0 + math.exp(-3.0 * r))))
    return feats


def sigil_from_embedding(embedding: np.ndarray | None,
                          fallback_seed: str = "") -> SigilSpec:
    """Compute a SigilSpec.

    If `embedding` is provided, derive the spec from its features. If not
    (or if the embedding is all-zero / NaN), derive deterministically from
    `fallback_seed` (typically the speaker label).
    """
    if embedding is not None:
        try:
            arr = np.asarray(embedding, dtype=np.float32)
            if not np.isfinite(arr).all():
                raise ValueError("non-finite values")
            feats = _embedding_features(arr)
        except Exception:
            feats = _hash_to_floats(fallback_seed or "fallback", 7)
    else:
        feats = _hash_to_floats(fallback_seed or "fallback", 7)

    # Map features → visual params. Each feature controls one axis.
    hue        = int(feats[0] * 360) % 360
    saturation = 35 + int(feats[1] * 50)         # 35..85
    lightness  = 40 + int(feats[2] * 25)         # 40..65
    shape      = SHAPES[int(feats[3] * len(SHAPES)) % len(SHAPES)]
    pattern    = PATTERNS[int(feats[4] * len(PATTERNS)) % len(PATTERNS)]
    ring_count = 1 + int(feats[5] * 4) % 4       # 1..4
    rotation   = int(feats[6] * 360) % 360
    return SigilSpec(
        hue=hue, saturation=saturation, lightness=lightness,
        shape=shape, pattern=pattern, ring_count=ring_count,
        rotation=rotation,
    )


# ---------------------------------------------------------------------------
# SigilSpec → SVG
# ---------------------------------------------------------------------------

def render_svg(spec: SigilSpec, size: int = 24) -> str:
    """Return a self-contained inline SVG string for the given spec."""
    hsl = f"hsl({spec.hue} {spec.saturation}% {spec.lightness}%)"
    inner_l = max(15, spec.lightness - 25)
    hsl_inner = f"hsl({spec.hue} {spec.saturation}% {inner_l}%)"
    cx = size / 2
    cy = size / 2
    r_outer = size * 0.46

    body = _shape_path(spec.shape, cx, cy, r_outer)
    inner = _pattern_paths(
        spec.pattern, cx, cy, r_outer * 0.55, spec.ring_count,
        spec.rotation, hsl_inner,
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" '
        f'width="{size}" height="{size}" aria-hidden="true">'
        f'<g fill="{hsl}">{body}</g>'
        f'<g fill="none" stroke="{hsl_inner}" stroke-width="1.2" '
        f'stroke-linecap="round">{inner}</g>'
        f'</svg>'
    )


def _shape_path(shape: str, cx: float, cy: float, r: float) -> str:
    if shape == "circle":
        return f'<circle cx="{cx}" cy="{cy}" r="{r:.2f}"/>'
    if shape == "square":
        s = r * 1.7
        return (
            f'<rect x="{cx - s / 2:.2f}" y="{cy - s / 2:.2f}" '
            f'width="{s:.2f}" height="{s:.2f}" rx="2"/>'
        )
    if shape == "diamond":
        return (
            f'<polygon points="'
            f'{cx},{cy - r:.2f} {cx + r:.2f},{cy} '
            f'{cx},{cy + r:.2f} {cx - r:.2f},{cy}"/>'
        )
    if shape == "triangle":
        return _polygon(cx, cy, r, sides=3, rotation_deg=-90)
    if shape == "hexagon":
        return _polygon(cx, cy, r, sides=6, rotation_deg=0)
    if shape == "blob":
        # 6-point blob: alternating radii to give a soft squircle look.
        pts = []
        for i in range(12):
            ang = 2 * math.pi * i / 12
            rr = r * (0.95 if i % 2 == 0 else 0.78)
            pts.append(f"{cx + rr * math.cos(ang):.2f},"
                       f"{cy + rr * math.sin(ang):.2f}")
        return f'<polygon points="{" ".join(pts)}"/>'
    # Default fallback.
    return f'<circle cx="{cx}" cy="{cy}" r="{r:.2f}"/>'


def _polygon(cx: float, cy: float, r: float, *, sides: int,
             rotation_deg: float) -> str:
    pts = []
    for i in range(sides):
        ang = math.radians(rotation_deg) + 2 * math.pi * i / sides
        pts.append(f"{cx + r * math.cos(ang):.2f},"
                   f"{cy + r * math.sin(ang):.2f}")
    return f'<polygon points="{" ".join(pts)}"/>'


def _pattern_paths(pattern: str, cx: float, cy: float, r: float,
                   ring_count: int, rotation_deg: int, color: str) -> str:
    # `color` is unused in the generated SVG (the parent <g> sets stroke)
    # but kept in the signature for symmetry / future fills.
    _ = color
    if pattern == "solid":
        return ""
    if pattern == "dot":
        return f'<circle cx="{cx}" cy="{cy}" r="{r * 0.30:.2f}" stroke="none" fill="currentColor"/>'
    if pattern in ("ring", "rings2", "rings3"):
        n = {"ring": 1, "rings2": 2, "rings3": 3}[pattern]
        out = []
        for i in range(n):
            rr = r * (0.95 - 0.30 * i)
            if rr <= 1.0:
                break
            out.append(f'<circle cx="{cx}" cy="{cy}" r="{rr:.2f}"/>')
        return "".join(out)
    if pattern == "cross":
        # Two perpendicular line segments rotated by `rotation_deg`.
        ang = math.radians(rotation_deg)
        dx, dy = r * math.cos(ang), r * math.sin(ang)
        out = [
            f'<line x1="{cx - dx:.2f}" y1="{cy - dy:.2f}" '
            f'x2="{cx + dx:.2f}" y2="{cy + dy:.2f}"/>',
            f'<line x1="{cx - dy:.2f}" y1="{cy + dx:.2f}" '
            f'x2="{cx + dy:.2f}" y2="{cy - dx:.2f}"/>',
        ]
        # Optional extra rings indicate ring_count even on cross pattern.
        for i in range(1, ring_count):
            rr = r * (0.95 - 0.25 * i)
            if rr > 1.0:
                out.append(f'<circle cx="{cx}" cy="{cy}" r="{rr:.2f}"/>')
        return "".join(out)
    return ""


def sigil_for_speaker(label: str,
                       embedding: np.ndarray | None = None,
                       size: int = 24) -> tuple[SigilSpec, str]:
    """Convenience: spec + rendered SVG for a speaker.

    Use this from the writer + UI bridges. `label` is the seed when
    `embedding` is None.
    """
    spec = sigil_from_embedding(embedding, fallback_seed=label)
    return spec, render_svg(spec, size=size)
