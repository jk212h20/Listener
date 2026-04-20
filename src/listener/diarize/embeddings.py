"""Per-speaker voice-embedding extraction.

Reuses the wespeaker model that pyannote already loads for diarization, so
no additional model download is required. Given an audio buffer + the
diarization turns produced by pyannote, returns one mean L2-normalized
embedding per cluster label.

These embeddings drive two features:
  * voiceprint sigils (`output/voiceprint.py`) — purely visual, immediate
  * cross-session profiles (`diarize/profiles.py`) — match clusters to
    previously-enrolled speakers by cosine similarity
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


# Minimum cumulative speech duration (seconds) we need from a cluster before
# we trust its embedding. Below this, the embedding is dominated by noise /
# breath / single phonemes and isn't useful for matching.
MIN_EMBED_SECONDS = 0.8


class SpeakerEmbedder:
    """Extract one embedding per cluster from (audio + turns).

    Wraps pyannote's `PretrainedSpeakerEmbedding`. Lazy-loads on first use
    so callers can construct it cheaply.
    """

    def __init__(self, embedding_model: Path, device: str | None = None):
        self.embedding_model = Path(embedding_model)
        if device is None:
            try:
                import torch
                device = "mps" if torch.backends.mps.is_available() else "cpu"
            except Exception:
                device = "cpu"
        self.device = device
        self._model = None
        self._torch = None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from pyannote.audio import Inference, Model

        if not self.embedding_model.exists():
            raise FileNotFoundError(self.embedding_model)

        logger.info("loading speaker-embedding model %s on %s",
                    self.embedding_model.name, self.device)
        m = Model.from_pretrained(str(self.embedding_model))
        try:
            m = m.to(torch.device(self.device))
        except Exception:
            logger.warning("falling back to CPU for embedder")
            self.device = "cpu"
            m = m.to("cpu")
        # window="whole" → one embedding per call (we slice audio ourselves).
        self._model = Inference(m, window="whole", device=torch.device(self.device))
        self._torch = torch

    # ------------------------------------------------------------------

    def embed_clip(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Return a single L2-normalized embedding for `audio`."""
        self.load()
        if audio.ndim != 1:
            audio = audio.flatten()
        torch = self._torch
        wav = torch.from_numpy(audio.astype(np.float32, copy=False)).unsqueeze(0)
        emb = self._model(
            {"waveform": wav, "sample_rate": int(sample_rate)}
        )
        # `Inference` returns either np.ndarray or SlidingWindowFeature
        # depending on window mode; with window="whole" it's an ndarray.
        arr = np.asarray(emb, dtype=np.float32).flatten()
        return _l2_normalize(arr)

    def embed_clusters(
        self,
        audio: np.ndarray,
        sample_rate: int,
        turns: list[tuple[float, float, str]],
        min_seconds: float = MIN_EMBED_SECONDS,
    ) -> dict[str, np.ndarray]:
        """For each distinct speaker label in `turns`, concatenate that
        speaker's audio and return one mean embedding.

        Clusters with less than `min_seconds` of speech are skipped (return
        dict won't have an entry).
        """
        if not turns:
            return {}
        # Group turn ranges by raw speaker label.
        by_label: dict[str, list[tuple[float, float]]] = {}
        for s, e, lab in turns:
            if e <= s:
                continue
            by_label.setdefault(lab, []).append((s, e))

        out: dict[str, np.ndarray] = {}
        for label, ranges in by_label.items():
            total = sum(e - s for s, e in ranges)
            if total < min_seconds:
                logger.debug("skip embedding for %s: only %.2fs of speech",
                             label, total)
                continue
            try:
                clip = _concat_ranges(audio, sample_rate, ranges)
                if clip.size < int(min_seconds * sample_rate):
                    continue
                out[label] = self.embed_clip(clip, sample_rate)
            except Exception:
                logger.exception("failed to embed cluster %s", label)
        return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _concat_ranges(audio: np.ndarray, sr: int,
                   ranges: list[tuple[float, float]]) -> np.ndarray:
    """Concatenate audio slices from `ranges` (in seconds)."""
    chunks = []
    n = len(audio)
    for s, e in ranges:
        i0 = max(0, int(s * sr))
        i1 = min(n, int(e * sr))
        if i1 > i0:
            chunks.append(audio[i0:i1])
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32, copy=False)


def _l2_normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return v.astype(np.float32, copy=False)
    return (v / n).astype(np.float32, copy=False)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity for already-normalized vectors."""
    if a.size == 0 or b.size == 0:
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
