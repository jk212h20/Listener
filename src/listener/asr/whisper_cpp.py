"""whisper.cpp ASR via pywhispercpp. Returns word-level timestamps.

Implementation notes:
- Word-level timing requires `token_timestamps=True` at model load and
  `max_len=1, split_on_word=True` at transcribe time. This makes whisper.cpp
  emit one "segment" per word (with leading-space text, which we strip).
- Segment timestamps from pywhispercpp are in **centiseconds** (1/100 s),
  i.e. multiply by 0.01 to get seconds.
- pywhispercpp accepts numpy arrays directly (mono float32 @ 16 kHz), so we
  don't need to round-trip through a wav file.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..output.transcript import Word


class WhisperCppASR:
    def __init__(self, model_path: Path, threads: int = 8, language: str = "en"):
        self.model_path = Path(model_path)
        self.threads = threads
        self.language = language
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        from pywhispercpp.model import Model

        # `token_timestamps=True` is required for word-level timing to be
        # populated by whisper.cpp.
        self._model = Model(
            str(self.model_path),
            n_threads=self.threads,
            language=self.language,
            token_timestamps=True,
            print_realtime=False,
            print_progress=False,
            print_timestamps=False,
        )

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16_000) -> list[Word]:
        """Return word-level results for one audio buffer."""
        if sample_rate != 16_000:
            raise ValueError(
                f"WhisperCppASR expects 16 kHz audio, got {sample_rate}. "
                "Resample upstream (FileSource handles this)."
            )
        if self._model is None:
            self.load()
        assert self._model is not None

        if audio.dtype != np.float32:
            audio = audio.astype(np.float32, copy=False)

        # max_len=1 + split_on_word=True → one segment per word.
        segments = self._model.transcribe(
            audio,
            max_len=1,
            split_on_word=True,
        )

        words: list[Word] = []
        for seg in segments:
            text = seg.text.strip()
            if not text:
                continue
            # pywhispercpp: t0/t1 are in centiseconds.
            words.append(
                Word(
                    start=seg.t0 / 100.0,
                    end=seg.t1 / 100.0,
                    text=text,
                )
            )
        return words

    def __del__(self):
        # pywhispercpp.Model.__del__ raises a noisy TypeError at interpreter
        # shutdown (it calls a C function that's already been GC'd). Drop our
        # reference first and silence any teardown error.
        try:
            self._model = None
        except Exception:
            pass
