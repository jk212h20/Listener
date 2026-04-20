"""End-to-end batch pipeline test.

Skipped automatically if:
  - the test fixture is missing (run scripts/make_fixture.sh)
  - the heavy ML deps aren't installed
  - the required model files aren't on disk

Slow: this loads pyannote + whisper-large-v3 and runs them on a 16s clip.
Marked `slow` so a normal `pytest -m "not slow"` skips it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "two_speakers.wav"


def _have_deps() -> bool:
    try:
        import pyannote.audio  # noqa: F401
        import pywhispercpp  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def _models_present() -> bool:
    from listener.config import load
    s = load()
    return all(p.exists() for p in [
        s.whisper_batch_model,
        s.pyannote_segmentation,
        s.pyannote_embedding,
        s.pyannote_pipeline_config,
    ])


@pytest.mark.slow
@pytest.mark.skipif(not FIXTURE.exists(), reason="run scripts/make_fixture.sh")
@pytest.mark.skipif(not _have_deps(), reason="ML deps not installed")
@pytest.mark.skipif(not _models_present(), reason="model files missing")
def test_batch_pipeline_end_to_end(tmp_path: Path):
    from listener.config import load
    from listener.pipeline.batch import run_batch

    settings = load()
    transcript, session_dir = run_batch(
        FIXTURE, settings, session_dir=tmp_path, label="test", num_speakers=2,
    )

    # Files exist
    for fname in ("audio.wav", "transcript.txt", "transcript.json",
                  "transcript.vtt", "transcript.srt"):
        assert (tmp_path / fname).exists(), f"missing: {fname}"

    # Found two speakers (the fixture has Samantha + Daniel, alternating)
    speakers = transcript.speakers()
    assert len(speakers) == 2, f"expected 2 speakers, got {speakers}"
    assert speakers == ["Speaker 1", "Speaker 2"]

    # Got at least 4 segments (4 alternating utterances)
    assert len(transcript.segments) >= 4

    # Speakers actually alternate at least somewhere (not just one big run)
    distinct_transitions = sum(
        1 for a, b in zip(transcript.segments, transcript.segments[1:])
        if a.speaker != b.speaker
    )
    assert distinct_transitions >= 2, "diarization didn't separate speakers"

    # JSON is well-formed and round-trippable
    data = json.loads((tmp_path / "transcript.json").read_text())
    assert data["speakers"] == ["Speaker 1", "Speaker 2"]
    assert all("words" in s for s in data["segments"])
