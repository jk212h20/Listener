"""Stable speaker → color mapping. Same speaker ID always gets the same color."""
from __future__ import annotations

# Tailwind-ish, high-contrast on white & dark backgrounds.
PALETTE = [
    "#2563eb",  # blue
    "#dc2626",  # red
    "#16a34a",  # green
    "#9333ea",  # purple
    "#ea580c",  # orange
    "#0891b2",  # cyan
    "#db2777",  # pink
    "#65a30d",  # lime
    "#7c3aed",  # violet
    "#0d9488",  # teal
]


def color_for(speaker: str) -> str:
    """Deterministic, stable across runs."""
    # Strip "Speaker " prefix if present so "Speaker 1" → index 1
    digits = "".join(c for c in speaker if c.isdigit())
    if digits:
        idx = int(digits) % len(PALETTE)
    else:
        idx = sum(map(ord, speaker)) % len(PALETTE)
    return PALETTE[idx]
