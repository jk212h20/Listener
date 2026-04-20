"""Rolling WAV writer for the live pipeline.

Opens a wav file at session start, appends frames as they arrive, closes on
stop. Uses soundfile.SoundFile in write mode for incremental writes.

Thread-safe for a single writer (we only call .write from one consumer).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf


class WavArchiver:
    def __init__(self, path: Path, sample_rate: int = 16_000, channels: int = 1):
        self.path = Path(path)
        self.sample_rate = sample_rate
        self.channels = channels
        self._sf: Optional[sf.SoundFile] = None

    def __enter__(self) -> "WavArchiver":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._sf = sf.SoundFile(
            str(self.path),
            mode="w",
            samplerate=self.sample_rate,
            channels=self.channels,
            subtype="PCM_16",
        )
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def write(self, chunk: np.ndarray) -> None:
        """Append a chunk. Accepts shape (N,) or (N, channels)."""
        if self._sf is None:
            raise RuntimeError("WavArchiver not opened (use as context manager)")
        if chunk.ndim == 1 and self.channels == 1:
            self._sf.write(chunk)
        elif chunk.ndim == 2 and chunk.shape[1] == self.channels:
            self._sf.write(chunk)
        elif chunk.ndim == 2 and self.channels == 1 and chunk.shape[1] > 1:
            # Downmix multi-channel → mono.
            self._sf.write(chunk.mean(axis=1))
        else:
            raise ValueError(
                f"WavArchiver: unexpected chunk shape {chunk.shape} "
                f"for channels={self.channels}"
            )

    def close(self) -> None:
        if self._sf is not None:
            self._sf.close()
            self._sf = None
