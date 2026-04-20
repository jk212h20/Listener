"""Smoke tests for LivePipeline configuration wiring.

These don't load any models. They only verify that constructor arguments
are stored on the instance and forwarded to the right places.
"""
from __future__ import annotations

from pathlib import Path

from listener.config import Settings
from listener.pipeline.live import LivePipeline


def _make_pipeline(tmp_path: Path, **kwargs) -> LivePipeline:
    s = Settings()
    return LivePipeline(s, tmp_path / "session", **kwargs)


def test_num_speakers_stored_when_passed(tmp_path: Path):
    p = _make_pipeline(tmp_path, num_speakers=3)
    assert p.num_speakers == 3


def test_num_speakers_defaults_to_none(tmp_path: Path):
    p = _make_pipeline(tmp_path)
    assert p.num_speakers is None


def test_num_speakers_zero_is_treated_as_none(tmp_path: Path):
    # The UI sends `null` for "auto", but defensive: a 0 from somewhere
    # shouldn't be passed to pyannote (it'd be a meaningless constraint).
    p = _make_pipeline(tmp_path, num_speakers=0)
    assert p.num_speakers is None


def test_default_live_model_is_medium():
    s = Settings()
    assert s.whisper_live_model.name == "ggml-medium.bin", (
        "live default should be ggml-medium.bin (M-series can sustain it "
        "and accuracy is materially better than small)"
    )
