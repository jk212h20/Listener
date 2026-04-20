"""Custom diart AudioSource that doesn't busy-wait.

diart's stock `MicrophoneAudioSource` pegs a CPU core polling a
`SimpleQueue.empty()` in a tight loop, which on CPU-saturated systems
causes sounddevice to drop audio frames (we lose ~10% of audio over
several minutes). This source uses a proper blocking queue with a sentinel
shutdown value so the reader thread sleeps until audio is available.

Drop-in replacement for `diart.sources.MicrophoneAudioSource`.
"""
from __future__ import annotations

import logging
import queue
from typing import Optional, Union

import numpy as np
import sounddevice as sd
from diart.sources import AudioSource

logger = logging.getLogger(__name__)

_SHUTDOWN = object()  # sentinel pushed onto the queue by close()


class CleanMicrophoneAudioSource(AudioSource):
    """Microphone source matching diart's interface but without the busy wait.

    Yields chunks of shape (1, block_size) — channels-first, mono — same
    convention as diart's stock source.
    """

    def __init__(
        self,
        block_duration: float = 0.5,
        device: Optional[Union[int, str, tuple[int, str]]] = None,
        preferred_sample_rate: int = 16_000,
    ):
        # Pick the lowest sample rate the device supports >= preferred.
        candidates = [preferred_sample_rate, 32_000, 44_100, 48_000]
        chosen_sr: Optional[int] = None
        for sr in candidates:
            try:
                sd.check_input_settings(device=device, samplerate=sr, channels=1)
                chosen_sr = sr
                break
            except Exception:
                continue
        if chosen_sr is None:
            raise RuntimeError(
                f"No supported input sample rate for device={device!r}"
            )

        super().__init__(f"input_device:{device}", chosen_sr)

        self.block_size = int(round(block_duration * chosen_sr))
        self._device = device
        self._queue: queue.Queue = queue.Queue()
        self._closed = False

        self._stream = sd.InputStream(
            channels=1,
            samplerate=chosen_sr,
            dtype="float32",
            blocksize=self.block_size,
            device=device,
            callback=self._audio_callback,
            latency="low",
        )

    # --- sounddevice callback (audio thread) -----------------------------

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            # status flags include input_overflow / underflow — log if non-trivial
            logger.debug("sounddevice status: %s", status)
        if self._closed:
            return
        # diart expects channels-first (1, N). indata is (N, 1).
        chunk = indata[:, [0]].T.copy()
        try:
            self._queue.put_nowait(chunk)
        except queue.Full:
            logger.warning("mic queue full; dropping chunk")

    # --- diart AudioSource interface -------------------------------------

    def read(self) -> None:
        """Block this thread, pulling chunks from the queue and pushing them
        to the rx Subject. Returns when close() is called."""
        try:
            self._stream.start()
        except Exception:
            logger.exception("failed to start mic stream")
            self.stream.on_completed()
            return

        try:
            while True:
                # Blocking get — releases the GIL and the CPU.
                item = self._queue.get()
                if item is _SHUTDOWN:
                    break
                self.stream.on_next(item)
        except Exception as e:
            logger.exception("mic read loop error")
            self.stream.on_error(e)
        finally:
            self.stream.on_completed()
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                logger.exception("error closing sounddevice stream")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Wake the read() loop so it can exit cleanly.
        self._queue.put(_SHUTDOWN)
