"""Audio sources: microphone (live) and file (batch).

Both yield mono float32 numpy arrays at the configured sample rate.

Three mic flavors:
  - `MicSource`        : one-shot recording (sd.rec), used by tests.
  - `MicCaptureSource` : continuous streaming via a background thread +
                         callback, used by the live pipeline when diarization
                         is deferred to stop().
  - The diart-owned `CleanMicrophoneAudioSource` (in diarize/mic_source.py)
                         is used when live diarization is requested.
"""
from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Optional, Protocol, Union

import numpy as np

logger = logging.getLogger(__name__)


class AudioSource(Protocol):
    sample_rate: int

    def stream(self) -> Iterator[np.ndarray]:
        """Yield audio chunks (mono float32, shape [N])."""
        ...


class MicSource:
    """One-shot microphone capture via sounddevice (blocking)."""

    def __init__(self, sample_rate: int = 16_000, device: int | str | None = None,
                 chunk_seconds: float = 0.5):
        self.sample_rate = sample_rate
        self.device = device
        self.chunk_seconds = chunk_seconds

    def record(self, duration_seconds: float) -> np.ndarray:
        """Block and record `duration_seconds` of mono float32 audio."""
        import sounddevice as sd

        n = int(duration_seconds * self.sample_rate)
        audio = sd.rec(
            n, samplerate=self.sample_rate, channels=1, dtype="float32",
            device=self.device,
        )
        sd.wait()
        return audio[:, 0]

    def stream(self) -> Iterator[np.ndarray]:
        """Yield rolling chunks until the iterator is closed.

        Note: prefer the diart-owned mic source in `listener.diarize.stream`
        for the live pipeline.
        """
        import sounddevice as sd

        chunk = int(self.chunk_seconds * self.sample_rate)
        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            device=self.device,
            blocksize=chunk,
        ) as s:
            while True:
                data, _overflowed = s.read(chunk)
                yield data[:, 0].copy()


class MicCaptureSource:
    """Continuous mic capture using a sounddevice callback + a background
    pump thread that pushes chunks to subscribers.

    Two ways to consume:
      * `subscribe(fn)` — fn(chunk: np.ndarray[N]) is called on the pump
        thread for every block. Use this when you want push semantics.
      * `stream()` — generator that yields chunks (blocking get).

    The pump thread guarantees we never busy-wait, so sounddevice's audio
    thread isn't starved by GIL contention.
    """

    # Try these candidate sample rates in order; first one the device accepts wins.
    _CANDIDATE_RATES = (16_000, 32_000, 44_100, 48_000)

    def __init__(
        self,
        sample_rate: int = 16_000,
        device: Optional[Union[int, str]] = None,
        chunk_seconds: float = 0.5,
    ):
        import sounddevice as sd

        # Pick the best supported rate >= preferred.
        chosen: Optional[int] = None
        for sr in self._CANDIDATE_RATES:
            if sr < sample_rate:
                continue
            try:
                sd.check_input_settings(device=device, samplerate=sr, channels=1)
                chosen = sr
                break
            except Exception:
                continue
        if chosen is None:
            raise RuntimeError(
                f"No supported input sample rate ≥ {sample_rate} for device={device!r}"
            )
        self.sample_rate = chosen
        self.device = device
        self.chunk_seconds = chunk_seconds
        self.block_size = int(round(chunk_seconds * chosen))

        self._subscribers: list[Callable[[np.ndarray], None]] = []
        self._queue: queue.Queue = queue.Queue(maxsize=64)
        self._stream = None
        self._pump_thread: Optional[threading.Thread] = None
        self._stop_evt = threading.Event()
        self._sentinel = object()
        self._overflow_count = 0

    # --- subscriber API ------------------------------------------------

    def subscribe(self, fn: Callable[[np.ndarray], None]) -> None:
        self._subscribers.append(fn)

    # --- lifecycle -----------------------------------------------------

    def start(self) -> None:
        import sounddevice as sd

        if self._stream is not None:
            return
        self._stop_evt.clear()
        self._stream = sd.InputStream(
            channels=1,
            samplerate=self.sample_rate,
            dtype="float32",
            blocksize=self.block_size,
            device=self.device,
            callback=self._audio_callback,
            latency="low",
        )
        self._pump_thread = threading.Thread(
            target=self._pump_loop, name="mic-pump", daemon=True
        )
        self._pump_thread.start()
        self._stream.start()

    def stop(self) -> None:
        if self._stream is None:
            return
        self._stop_evt.set()
        try:
            self._queue.put_nowait(self._sentinel)
        except queue.Full:
            pass
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            logger.exception("error closing mic stream")
        self._stream = None
        if self._pump_thread is not None:
            self._pump_thread.join(timeout=2.0)
            self._pump_thread = None
        if self._overflow_count:
            logger.warning(
                "mic input_overflow events: %d (audio thread couldn't deliver "
                "chunks fast enough — some samples dropped)",
                self._overflow_count,
            )

    # --- internals -----------------------------------------------------

    def _audio_callback(self, indata, frames, time_info, status):
        # NB: runs on sounddevice's audio thread. Do as little as possible.
        if status and status.input_overflow:
            self._overflow_count += 1
        if self._stop_evt.is_set():
            return
        # Copy out of sounddevice's reusable buffer; squeeze to mono 1-D.
        chunk = indata[:, 0].copy()
        try:
            self._queue.put_nowait(chunk)
        except queue.Full:
            # Drop oldest, push newest — better than blocking the audio thread.
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(chunk)
            except Exception:
                pass

    def _pump_loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                item = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is self._sentinel:
                break
            for fn in list(self._subscribers):
                try:
                    fn(item)
                except Exception:
                    logger.exception("mic subscriber raised")

    # --- generator-style consumption (optional) ------------------------

    def stream(self) -> Iterator[np.ndarray]:
        """Yield chunks. Caller must call start() first and stop() when done."""
        # Local queue so we don't fight the pump thread.
        local: queue.Queue = queue.Queue(maxsize=64)
        self.subscribe(lambda c: local.put(c))
        while not self._stop_evt.is_set():
            try:
                yield local.get(timeout=0.5)
            except queue.Empty:
                continue


class FileSource:
    """Read a wav/flac/mp3 file. Decodes to mono float32 at `sample_rate`."""

    def __init__(self, path: Path, sample_rate: int = 16_000, chunk_seconds: float = 30.0):
        self.path = Path(path)
        self.sample_rate = sample_rate
        self.chunk_seconds = chunk_seconds

    def stream(self) -> Iterator[np.ndarray]:
        full = self.load_full()
        chunk = int(self.chunk_seconds * self.sample_rate)
        for i in range(0, len(full), chunk):
            yield full[i : i + chunk]

    def load_full(self) -> np.ndarray:
        """Load entire file → mono float32 @ self.sample_rate."""
        import soundfile as sf

        data, sr = sf.read(str(self.path), dtype="float32", always_2d=True)
        if data.shape[1] > 1:
            data = data.mean(axis=1, keepdims=True)
        data = data[:, 0]

        if sr != self.sample_rate:
            data = _resample(data, sr, self.sample_rate)
        return data.astype(np.float32, copy=False)


def _resample(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample mono audio src_sr → dst_sr using torchaudio (sinc interp)."""
    import torch
    import torchaudio.functional as F

    t = torch.from_numpy(audio).unsqueeze(0)
    out = F.resample(t, src_sr, dst_sr)
    return out.squeeze(0).numpy()
