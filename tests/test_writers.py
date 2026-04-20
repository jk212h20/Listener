import json
from pathlib import Path

from listener.output import Segment, Transcript, write_all
from listener.output.colors import color_for


def _sample() -> Transcript:
    t = Transcript(label="test")
    t.add(Segment(start=0.0, end=1.5, speaker="Speaker 1", text="Hello there."))
    t.add(Segment(start=1.5, end=3.2, speaker="Speaker 2", text="General Kenobi!"))
    return t


def test_write_all_creates_four_files(tmp_path: Path):
    paths = write_all(_sample(), tmp_path)
    for fmt in ("txt", "json", "vtt", "srt"):
        assert paths[fmt].exists()
        assert paths[fmt].stat().st_size > 0


def test_json_roundtrip(tmp_path: Path):
    paths = write_all(_sample(), tmp_path)
    data = json.loads(paths["json"].read_text())
    assert data["speakers"] == ["Speaker 1", "Speaker 2"]
    assert len(data["segments"]) == 2
    assert data["segments"][1]["text"] == "General Kenobi!"


def test_txt_format(tmp_path: Path):
    paths = write_all(_sample(), tmp_path)
    txt = paths["txt"].read_text()
    assert "Speaker 1: Hello there." in txt
    assert "Speaker 2: General Kenobi!" in txt
    assert "[00:00:00.000]" in txt


def test_srt_has_indices_and_arrows(tmp_path: Path):
    paths = write_all(_sample(), tmp_path)
    srt = paths["srt"].read_text()
    assert srt.startswith("1\n")
    assert " --> " in srt
    # SRT uses comma for ms separator
    assert "00:00:00,000" in srt


def test_vtt_starts_with_header(tmp_path: Path):
    paths = write_all(_sample(), tmp_path)
    vtt = paths["vtt"].read_text()
    assert vtt.startswith("WEBVTT")


def test_color_stable_for_same_speaker():
    assert color_for("Speaker 1") == color_for("Speaker 1")
    assert color_for("Speaker 1") != color_for("Speaker 2")
