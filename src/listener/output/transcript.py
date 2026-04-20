"""Canonical in-memory transcript representation.

Every pipeline (live + batch) produces a Transcript; every writer consumes one.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable


@dataclass(slots=True)
class Word:
    start: float          # seconds from session start
    end: float
    text: str
    confidence: float | None = None


@dataclass(slots=True)
class Segment:
    """One contiguous utterance by one speaker."""
    start: float
    end: float
    speaker: str          # "Speaker 1", "Speaker 2", ...
    text: str
    words: list[Word] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(slots=True)
class Transcript:
    segments: list[Segment] = field(default_factory=list)
    started_at: datetime = field(default_factory=datetime.now)
    sample_rate: int = 16_000
    label: str = ""

    def add(self, seg: Segment) -> None:
        self.segments.append(seg)

    def extend(self, segs: Iterable[Segment]) -> None:
        self.segments.extend(segs)

    def speakers(self) -> list[str]:
        seen: dict[str, None] = {}
        for s in self.segments:
            seen.setdefault(s.speaker, None)
        return list(seen)
