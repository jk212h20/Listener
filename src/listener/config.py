"""Runtime configuration. All paths default to repo-relative locations."""
from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"
SESSIONS_DIR = REPO_ROOT / "sessions"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LISTENER_", env_file=".env", extra="ignore")

    # Audio
    sample_rate: int = 16_000
    channels: int = 1
    input_device: int | str | None = None  # None = system default

    # Models
    # Default live model: medium. On Apple Silicon (M-series) it sustains
    # realtime with much better accuracy than `small`. Override via
    # LISTENER_WHISPER_LIVE_MODEL or the New Session UI dropdown.
    whisper_live_model: Path = MODELS_DIR / "whisper-cpp" / "ggml-medium.bin"
    whisper_batch_model: Path = MODELS_DIR / "whisper-cpp" / "ggml-large-v3.bin"
    pyannote_segmentation: Path = MODELS_DIR / "pyannote" / "segmentation-3.0.bin"
    pyannote_embedding: Path = MODELS_DIR / "pyannote" / "wespeaker-voxceleb-resnet34-LM.bin"
    pyannote_pipeline_config: Path = (
        MODELS_DIR / "pyannote" / "speaker-diarization-3.1.config.yaml"
    )
    # Forced alignment (M4b): wav2vec2-base-960h. ~360 MB. Used as a
    # post-Whisper second pass to refine word timestamps to ~±20 ms.
    wav2vec2_model: Path = MODELS_DIR / "wav2vec2" / "wav2vec2-base-960h"
    forced_align_enabled: bool = True

    # Speaker profiles (M4c): JSON-backed cross-session voice identity.
    # Defaults to a project-local file so everything lives in one tree.
    profiles_path: Path = MODELS_DIR / "profiles" / "profiles.json"
    profile_match_threshold: float = 0.40
    profile_match_margin: float = 0.05

    # Storage
    sessions_dir: Path = SESSIONS_DIR

    # Web UI
    web_host: str = "127.0.0.1"
    web_port: int = 8765

    # Live tuning
    live_chunk_seconds: float = 3.0
    live_overlap_seconds: float = 0.5
    diart_step_seconds: float = 0.5
    diart_latency_seconds: float = 1.0

    # Whisper inference
    whisper_threads: int = Field(default=8, ge=1)
    whisper_language: str = "en"

    # Alignment / boundary smoothing (M4a)
    align_min_turn_seconds: float = 0.30
    align_merge_gap_seconds: float = 1.0
    align_snap_gap_seconds: float = 0.20
    align_snap_window_seconds: float = 0.40


def load() -> Settings:
    return Settings()
