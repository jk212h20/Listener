"""Serialize a Transcript to txt / json / vtt / srt."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .transcript import Transcript
from .voiceprint import sigil_from_embedding


def _ts(seconds: float, sep: str = ".") -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def write_txt(t: Transcript, path: Path) -> None:
    lines = []
    for seg in t.segments:
        lines.append(f"[{_ts(seg.start)}] {seg.speaker}: {seg.text.strip()}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_json(t: Transcript, path: Path,
               embeddings: dict[str, "np.ndarray"] | None = None) -> None:
    """Write the canonical transcript.json. If `embeddings` is supplied,
    include a per-speaker `sigils` map so UI consumers don't have to
    re-derive them."""
    sigils = {}
    for spk in t.speakers():
        emb = embeddings.get(spk) if embeddings else None
        spec = sigil_from_embedding(emb, fallback_seed=spk)
        sigils[spk] = spec.to_dict()
    data = {
        "started_at": t.started_at.isoformat(),
        "sample_rate": t.sample_rate,
        "label": t.label,
        "speakers": t.speakers(),
        "sigils": sigils,
        "segments": [asdict(s) for s in t.segments],
    }
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def write_embeddings(embeddings: dict[str, "np.ndarray"], path: Path) -> None:
    """Persist per-speaker embeddings as a sidecar JSON. Skipped if empty.

    Format: {"speaker_label": [float, float, ...], ...}
    """
    if not embeddings:
        if path.exists():
            path.unlink()
        return
    payload = {k: [float(x) for x in v.tolist()] for k, v in embeddings.items()}
    path.write_text(json.dumps(payload), encoding="utf-8")


def write_vtt(t: Transcript, path: Path) -> None:
    out = ["WEBVTT", ""]
    for seg in t.segments:
        out.append(f"{_ts(seg.start)} --> {_ts(seg.end)}")
        out.append(f"<v {seg.speaker}>{seg.text.strip()}")
        out.append("")
    path.write_text("\n".join(out), encoding="utf-8")


def write_srt(t: Transcript, path: Path) -> None:
    out = []
    for i, seg in enumerate(t.segments, start=1):
        out.append(str(i))
        out.append(f"{_ts(seg.start, sep=',')} --> {_ts(seg.end, sep=',')}")
        out.append(f"{seg.speaker}: {seg.text.strip()}")
        out.append("")
    path.write_text("\n".join(out), encoding="utf-8")


def write_all(t: Transcript, session_dir: Path,
              embeddings: dict[str, "np.ndarray"] | None = None,
              ) -> dict[str, Path]:
    """Write every supported format. Returns map of format → path.

    If `embeddings` are supplied, also writes `embeddings.json` and
    inlines the derived sigil specs into transcript.json.
    """
    session_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "txt": session_dir / "transcript.txt",
        "json": session_dir / "transcript.json",
        "vtt": session_dir / "transcript.vtt",
        "srt": session_dir / "transcript.srt",
    }
    write_txt(t, paths["txt"])
    write_json(t, paths["json"], embeddings=embeddings)
    write_vtt(t, paths["vtt"])
    write_srt(t, paths["srt"])
    if embeddings:
        emb_path = session_dir / "embeddings.json"
        write_embeddings(embeddings, emb_path)
        paths["embeddings"] = emb_path
    return paths
