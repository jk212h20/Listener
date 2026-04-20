"""Streaming diarization via diart.

We let diart own the microphone (it manages a sounddevice stream internally
and exposes the audio as an Rx observable). Other consumers — the WAV
archiver and the chunked ASR — subscribe to the same observable so we don't
need to manage two parallel mic streams.

Design:
- `StreamDiarizer.start()` constructs the diart Pipeline, MicrophoneAudioSource,
  and StreamingInference, then runs it in a background thread.
- `audio_observable` exposes the raw mic chunks (Rx Subject) for tap-off.
- Diarization emissions (Annotation per chunk) are forwarded through user
  callbacks registered via `on_annotation`.
- `stop()` cleanly tears everything down.

All diart's internal model loads accept local file paths via
`SegmentationModel.from_pretrained(str(path))`.
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class StreamDiarizer:
    def __init__(
        self,
        segmentation_model: Path,
        embedding_model: Path,
        step_seconds: float = 0.5,
        latency_seconds: float = 1.0,
        sample_rate: int = 16_000,
        device_index: int | str | None = None,
        max_speakers: int = 8,
    ):
        self.segmentation_model = Path(segmentation_model)
        self.embedding_model = Path(embedding_model)
        self.step_seconds = step_seconds
        self.latency_seconds = latency_seconds
        self.sample_rate = sample_rate
        self.device_index = device_index
        self.max_speakers = max_speakers

        self._pipeline = None
        self._source = None
        self._inference = None
        self._thread: threading.Thread | None = None
        self._stop_requested = False
        self._annotation_callbacks: list[Callable[[Any, Any], None]] = []

    @property
    def audio_observable(self):
        """Rx Subject emitting raw audio chunks. Subscribe extra consumers here."""
        if self._source is None:
            raise RuntimeError("StreamDiarizer not started")
        return self._source.stream

    def on_annotation(self, callback: Callable[[Any, Any], None]) -> None:
        """Register a callback `(annotation, waveform) -> None` per inference step."""
        self._annotation_callbacks.append(callback)

    def _build(self):
        from diart import SpeakerDiarization, SpeakerDiarizationConfig
        from diart.models import EmbeddingModel, SegmentationModel

        from .mic_source import CleanMicrophoneAudioSource

        seg = SegmentationModel.from_pretrained(str(self.segmentation_model))
        emb = EmbeddingModel.from_pretrained(str(self.embedding_model))

        config = SpeakerDiarizationConfig(
            segmentation=seg,
            embedding=emb,
            step=self.step_seconds,
            latency=self.latency_seconds,
            sample_rate=self.sample_rate,
            max_speakers=self.max_speakers,
        )
        self._pipeline = SpeakerDiarization(config)
        # Use our blocking-queue mic source rather than diart's busy-wait one
        # — the stock implementation pegs a CPU core and causes audio drops
        # under load (~10% sample loss on M4 Max).
        self._source = CleanMicrophoneAudioSource(
            block_duration=self.step_seconds,
            device=self.device_index,
            preferred_sample_rate=self.sample_rate,
        )
        # Sanity check: diart's mic source has a fixed sample rate; if it
        # doesn't match what we want, abort early.
        if self._source.sample_rate != self.sample_rate:
            logger.warning(
                "diart MicrophoneAudioSource sample_rate=%d differs from "
                "configured %d; using diart's value.",
                self._source.sample_rate, self.sample_rate,
            )
            self.sample_rate = self._source.sample_rate

    def start(self) -> None:
        """Build pipeline + source, attach observers, start streaming in a worker thread."""
        from diart.inference import StreamingInference

        self._build()
        assert self._pipeline is not None and self._source is not None

        # Use show_progress=False — we have our own UI surface (web).
        self._inference = StreamingInference(
            pipeline=self._pipeline,
            source=self._source,
            do_profile=False,
            do_plot=False,
            show_progress=False,
        )

        # Attach annotation callbacks to the inference output stream.
        # `self._inference.stream` emits (Annotation, Waveform) tuples.
        def _dispatch(item):
            try:
                annotation, waveform = item
            except (TypeError, ValueError):
                annotation, waveform = item, None
            for cb in self._annotation_callbacks:
                try:
                    cb(annotation, waveform)
                except Exception:
                    logger.exception("annotation callback raised")

        self._inference.stream.subscribe(on_next=_dispatch)

        # Run the blocking inference loop in a daemon thread so the asyncio
        # event loop in the main thread stays responsive.
        def _run():
            try:
                self._inference()
            except Exception as e:
                # diart's mic source busy-waits on a SimpleQueue and raises
                # _queue.Empty on close — expected during shutdown, not an
                # error worth logging loudly.
                if self._stop_requested and "Empty" in type(e).__name__:
                    logger.debug("diart inference loop ended on shutdown")
                else:
                    logger.exception("StreamingInference loop crashed")

        self._stop_requested = False
        self._thread = threading.Thread(target=_run, name="diart-inference", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_requested = True
        if self._source is not None:
            try:
                self._source.close()
            except Exception:
                logger.exception("error closing diart source")
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
