"""Batch diarization via pyannote.audio Pipeline.

Loads pyannote/speaker-diarization-3.1 entirely from local files (no network).
The trick: the upstream pipeline config refers to segmentation/embedding by
HF repo IDs. We patch a copy of that config to point at our local model files
before handing it to pyannote.

Returns a list of (start, end, raw_speaker_id) tuples. The aligner is
responsible for normalizing labels via `pipeline.align.normalize_speaker_labels`.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import yaml


class BatchDiarizer:
    def __init__(self, pipeline_config: Path, segmentation_model: Path,
                 embedding_model: Path):
        self.pipeline_config = Path(pipeline_config)
        self.segmentation_model = Path(segmentation_model)
        self.embedding_model = Path(embedding_model)
        self._pipeline = None
        self._patched_config_path: Path | None = None

    def _patch_config(self) -> Path:
        """Write a temp copy of the pipeline config that points at local model files."""
        cfg = yaml.safe_load(self.pipeline_config.read_text())
        params = cfg.setdefault("pipeline", {}).setdefault("params", {})
        params["segmentation"] = str(self.segmentation_model)
        params["embedding"] = str(self.embedding_model)

        # Write to a temp file we keep alive for the lifetime of the process.
        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False, prefix="listener_pyannote_"
        )
        yaml.safe_dump(cfg, tmp)
        tmp.close()
        return Path(tmp.name)

    def load(self) -> None:
        if self._pipeline is not None:
            return
        from pyannote.audio import Pipeline

        self._patched_config_path = self._patch_config()
        self._pipeline = Pipeline.from_pretrained(str(self._patched_config_path))
        if self._pipeline is None:
            raise RuntimeError(
                "pyannote Pipeline.from_pretrained returned None — "
                "the local config likely failed to load. "
                f"Patched config at: {self._patched_config_path}"
            )

    def diarize(self, audio: np.ndarray, sample_rate: int = 16_000,
                num_speakers: int | None = None,
                min_speakers: int | None = None,
                max_speakers: int | None = None,
                ) -> list[tuple[float, float, str]]:
        """Returns list of (start_s, end_s, raw_speaker_label).

        Optional speaker-count constraints help when you know the true count.
        """
        if self._pipeline is None:
            self.load()
        assert self._pipeline is not None

        import torch

        # pyannote expects a dict {"waveform": tensor[1, N], "sample_rate": int}
        # or a file path. We pass the in-memory tensor.
        waveform = torch.from_numpy(audio.astype(np.float32, copy=False)).unsqueeze(0)
        kwargs: dict = {}
        if num_speakers is not None:
            kwargs["num_speakers"] = num_speakers
        if min_speakers is not None:
            kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            kwargs["max_speakers"] = max_speakers

        diar = self._pipeline(
            {"waveform": waveform, "sample_rate": sample_rate},
            **kwargs,
        )

        out: list[tuple[float, float, str]] = []
        for turn, _, speaker in diar.itertracks(yield_label=True):
            out.append((float(turn.start), float(turn.end), str(speaker)))
        out.sort(key=lambda t: t[0])
        return out
