"""Session management: stateful service holding past sessions + at most one
active LivePipeline.

The web server starts in ``idle`` mode (no pipeline). The UI calls
``start()`` to begin recording, ``pause()`` / ``resume()`` to pause, and
``stop()`` to finalize. After stop the pipeline transitions through
``finalizing`` (post-stop diarization in a worker thread) to ``idle``,
ready for the next session.

The list of past sessions is rebuilt from disk by scanning ``sessions_dir``
for directories containing a ``transcript.json``.
"""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from ..config import MODELS_DIR, Settings
from ..output import Transcript

logger = logging.getLogger(__name__)


# --- Session record (disk view) -------------------------------------------


@dataclass
class SessionRecord:
    """Lightweight summary of a saved session, derived from disk."""
    id: str                    # directory name
    path: str                  # absolute path
    label: str
    started_at: Optional[str]  # ISO8601
    duration: float            # seconds (audio.wav)
    n_segments: int
    n_speakers: int
    has_transcript: bool       # transcript.json present
    has_audio: bool            # audio.wav present
    finalizing: bool = False   # set by manager when post-stop diar is running

    @classmethod
    def from_dir(cls, d: Path, *, finalizing: bool = False) -> "SessionRecord":
        json_path = d / "transcript.json"
        wav_path = d / "audio.wav"
        label = ""
        started_at: Optional[str] = None
        n_segments = 0
        n_speakers = 0
        if json_path.exists():
            try:
                data = json.loads(json_path.read_text())
                label = data.get("label", "") or ""
                started_at = data.get("started_at")
                segs = data.get("segments", [])
                n_segments = len(segs)
                n_speakers = len({s.get("speaker") for s in segs})
            except Exception:
                logger.exception("failed to read %s", json_path)
        # If label still empty, derive from dir suffix after the timestamp.
        if not label:
            tail = d.name.split("_", 2)
            label = tail[2] if len(tail) > 2 else ""
        # Started_at fallback: parse from dir name (YYYY-MM-DD_HHMMSS_label).
        if not started_at:
            try:
                stem = "_".join(d.name.split("_")[:2])
                started_at = datetime.strptime(stem, "%Y-%m-%d_%H%M%S").isoformat()
            except Exception:
                started_at = None
        duration = 0.0
        if wav_path.exists():
            try:
                # WAV header is 44 bytes; mono PCM_16 @ 16kHz = 32000 bytes/s.
                duration = max(0.0, (wav_path.stat().st_size - 44) / 32000.0)
            except Exception:
                duration = 0.0
        return cls(
            id=d.name,
            path=str(d.resolve()),
            label=label,
            started_at=started_at,
            duration=duration,
            n_segments=n_segments,
            n_speakers=n_speakers,
            has_transcript=json_path.exists(),
            has_audio=wav_path.exists(),
            finalizing=finalizing,
        )


# --- SessionManager -------------------------------------------------------


class SessionManager:
    """Singleton state for the always-on server.

    Owns:
      - the Settings (sessions dir, model paths, defaults)
      - the in-progress LivePipeline (or None)
      - background finalization threads (post-stop diarization)
      - subscribers for state-change notifications

    Thread-safety: all mutating methods take ``self._lock``. Read-only views
    return snapshots (dicts) so callers can inspect without locking.
    """

    # Lifecycle states
    IDLE = "idle"
    STARTING = "starting"
    LIVE = "live"
    PAUSED = "paused"
    STOPPING = "stopping"
    FINALIZING = "finalizing"

    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.RLock()
        self._state = self.IDLE
        self._pipeline = None        # type: Optional[Any]  # LivePipeline
        self._session_dir: Optional[Path] = None
        self._session_label: str = ""
        self._asr_model_name: str = settings.whisper_live_model.name
        self._live_diarize: bool = False
        self._num_speakers: int | None = None
        self._finalizing_ids: set[str] = set()
        self._error: Optional[str] = None

        # Sinks invoked when something significant changes (state or sessions).
        self._state_subscribers: list[Callable[[dict], None]] = []
        self._sessions_subscribers: list[Callable[[list[dict]], None]] = []

        # Pipeline-event sinks (level/active/words/segment) so the web Hub can
        # forward to clients. Stored here so we can re-attach them across
        # multiple session starts.
        self._pipeline_segment_sinks: list[Callable] = []
        self._pipeline_level_sinks: list[Callable] = []
        self._pipeline_active_sinks: list[Callable] = []
        self._pipeline_words_sinks: list[Callable] = []

    # --- subscriber registration ----------------------------------------

    def on_state(self, fn: Callable[[dict], None]) -> None:
        self._state_subscribers.append(fn)

    def on_sessions(self, fn: Callable[[list[dict]], None]) -> None:
        self._sessions_subscribers.append(fn)

    def on_pipeline_segment(self, fn: Callable) -> None:
        self._pipeline_segment_sinks.append(fn)

    def on_pipeline_level(self, fn: Callable) -> None:
        self._pipeline_level_sinks.append(fn)

    def on_pipeline_active(self, fn: Callable) -> None:
        self._pipeline_active_sinks.append(fn)

    def on_pipeline_words(self, fn: Callable) -> None:
        self._pipeline_words_sinks.append(fn)

    # --- state introspection --------------------------------------------

    def state_dict(self) -> dict:
        with self._lock:
            d: dict[str, Any] = {
                "state": self._state,
                "label": self._session_label,
                "asr_model": self._asr_model_name,
                "live_diarize": self._live_diarize,
                "num_speakers": self._num_speakers,
                "session_id": self._session_dir.name if self._session_dir else None,
                "session_dir": str(self._session_dir) if self._session_dir else None,
                "started_at": None,
                "error": self._error,
                "finalizing_ids": sorted(self._finalizing_ids),
            }
            if self._pipeline is not None:
                d["started_at"] = self._pipeline.transcript.started_at.isoformat()
                d["sample_rate"] = self._pipeline.transcript.sample_rate
                d["chunk_seconds"] = self.settings.live_chunk_seconds
            return d

    def list_sessions(self) -> list[dict]:
        """List sessions on disk, newest first."""
        out: list[dict] = []
        sd = self.settings.sessions_dir
        if not sd.exists():
            return out
        with self._lock:
            finalizing = set(self._finalizing_ids)
            active_id = self._session_dir.name if self._session_dir else None
        for d in sorted(sd.iterdir(), reverse=True):
            if not d.is_dir():
                continue
            try:
                rec = SessionRecord.from_dir(d, finalizing=(d.name in finalizing))
            except Exception:
                logger.exception("scanning %s", d)
                continue
            data = asdict(rec)
            data["active"] = (d.name == active_id)
            out.append(data)
        return out

    def session_detail(self, session_id: str) -> Optional[dict]:
        sd = self.settings.sessions_dir / session_id
        if not sd.is_dir() or not sd.resolve().is_relative_to(self.settings.sessions_dir.resolve()):
            return None
        json_path = sd / "transcript.json"
        rec = SessionRecord.from_dir(sd, finalizing=(session_id in self._finalizing_ids))
        data = asdict(rec)
        data["active"] = (self._session_dir is not None and self._session_dir.name == session_id)
        # Files present
        files = []
        for name in ("transcript.txt", "transcript.json", "transcript.vtt",
                     "transcript.srt", "audio.wav"):
            f = sd / name
            if f.exists():
                files.append({
                    "name": name,
                    "size": f.stat().st_size,
                    "url": f"/api/sessions/{session_id}/files/{name}",
                })
        data["files"] = files
        # Full transcript JSON (segments) for review pane.
        if json_path.exists():
            try:
                data["transcript"] = json.loads(json_path.read_text())
            except Exception:
                logger.exception("failed reading %s", json_path)
                data["transcript"] = None
        else:
            data["transcript"] = None
        return data

    def file_path(self, session_id: str, filename: str) -> Optional[Path]:
        """Return absolute path of a file inside the session dir, or None
        if it doesn't exist or escapes the sessions tree."""
        sd_root = self.settings.sessions_dir.resolve()
        candidate = (sd_root / session_id / filename).resolve()
        try:
            candidate.relative_to(sd_root)
        except ValueError:
            return None  # escape attempt
        if not candidate.exists() or not candidate.is_file():
            return None
        return candidate

    # --- profile enrollment ---------------------------------------------

    def enroll_profile_from_session(
        self, session_id: str, speaker_label: str, name: str,
    ) -> dict:
        """Build a Profile by concatenating all `speaker_label` audio from
        the given saved session and embedding it. Returns the profile dict.

        Imports happen lazily so this never costs anything until used.
        """
        import json as _json

        from ..audio import FileSource
        from ..diarize import ProfileStore, SpeakerEmbedder

        sd = self.session_dir(session_id)
        if sd is None:
            raise FileNotFoundError(f"session {session_id} not found")
        wav = sd / "audio.wav"
        tx_path = sd / "transcript.json"
        if not wav.exists() or not tx_path.exists():
            raise FileNotFoundError("session missing audio.wav or transcript.json")

        # Load transcript and pull out speaker_label segment time ranges.
        try:
            data = _json.loads(tx_path.read_text())
        except Exception as e:
            raise RuntimeError(f"could not parse transcript.json: {e}")
        ranges = [
            (float(seg["start"]), float(seg["end"]))
            for seg in data.get("segments", [])
            if seg.get("speaker") == speaker_label
        ]
        if not ranges:
            raise ValueError(
                f"no segments found for speaker {speaker_label!r}"
            )
        total = sum(e - s for s, e in ranges)
        if total < 1.0:
            raise ValueError(
                f"only {total:.1f}s of speech for {speaker_label!r}; "
                "need at least 1s for a usable profile"
            )

        # Load audio, splice the ranges, embed, save.
        sr = self.settings.sample_rate
        audio = FileSource(wav, sample_rate=sr).load_full()
        from ..diarize.embeddings import _concat_ranges
        clip = _concat_ranges(audio, sr, ranges)
        embedder = SpeakerEmbedder(self.settings.pyannote_embedding)
        embedder.load()
        emb = embedder.embed_clip(clip, sr)

        store = ProfileStore(self.settings.profiles_path)
        prof = store.add(
            name=name, embedding=emb, enrollment_seconds=total,
            notes=f"enrolled from session {session_id}, speaker {speaker_label}",
        )
        return prof.to_dict()

    def list_profiles(self) -> list[dict]:
        from ..diarize import ProfileStore
        return [p.to_dict() for p in ProfileStore(self.settings.profiles_path).list()]

    def rename_profile(self, profile_id: str, name: str) -> bool:
        from ..diarize import ProfileStore
        return ProfileStore(self.settings.profiles_path).rename(profile_id, name)

    def delete_profile(self, profile_id: str) -> bool:
        from ..diarize import ProfileStore
        return ProfileStore(self.settings.profiles_path).delete(profile_id)

    def session_dir(self, session_id: str) -> Optional[Path]:
        sd_root = self.settings.sessions_dir.resolve()
        candidate = (sd_root / session_id).resolve()
        try:
            candidate.relative_to(sd_root)
        except ValueError:
            return None
        if not candidate.is_dir():
            return None
        return candidate

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            if self._session_dir is not None and self._session_dir.name == session_id:
                raise RuntimeError("cannot delete the active session")
            if session_id in self._finalizing_ids:
                raise RuntimeError("cannot delete a session that is finalizing")
        d = self.session_dir(session_id)
        if d is None:
            return False
        import shutil
        shutil.rmtree(d)
        logger.info("deleted session %s", session_id)
        self._notify_sessions()
        return True

    # --- pipeline lifecycle ---------------------------------------------

    def start(
        self,
        label: str = "",
        asr_model: Optional[str] = None,
        live_diarize: bool = False,
        num_speakers: Optional[int] = None,
    ) -> dict:
        """Begin a new live session. Returns the new state dict."""
        with self._lock:
            if self._state not in (self.IDLE,):
                raise RuntimeError(f"cannot start: current state is {self._state}")
            self._state = self.STARTING
            self._error = None

        # Resolve ASR model selection.
        s = self.settings
        if asr_model:
            model_path = MODELS_DIR / "whisper-cpp" / f"ggml-{asr_model}.bin"
            if not model_path.exists():
                with self._lock:
                    self._state = self.IDLE
                    self._error = f"model file not found: {model_path.name}"
                self._notify_state()
                raise FileNotFoundError(model_path)
            s.whisper_live_model = model_path

        # Make session dir.
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        clean_label = (label or "").strip().replace("/", "_")
        name = f"{stamp}_{clean_label}" if clean_label else stamp
        sd = (s.sessions_dir / name)
        sd.mkdir(parents=True, exist_ok=True)

        # Build pipeline. Done outside the lock because it loads the model.
        from ..pipeline.live import LivePipeline
        try:
            pipeline = LivePipeline(
                s, sd, label=clean_label,
                live_diarize=live_diarize,
                num_speakers=num_speakers,
            )
            for sink in self._pipeline_segment_sinks:
                pipeline.on_segment(sink)
            for sink in self._pipeline_level_sinks:
                pipeline.on_level(sink)
            for sink in self._pipeline_active_sinks:
                pipeline.on_active(sink)
            for sink in self._pipeline_words_sinks:
                pipeline.on_words(sink)
            pipeline.start()
        except Exception as e:
            logger.exception("pipeline start failed")
            with self._lock:
                self._state = self.IDLE
                self._error = str(e)
            self._notify_state()
            raise

        with self._lock:
            self._pipeline = pipeline
            self._session_dir = sd
            self._session_label = clean_label
            self._asr_model_name = s.whisper_live_model.name
            self._live_diarize = bool(live_diarize)
            self._num_speakers = int(num_speakers) if num_speakers else None
            self._state = self.LIVE
        logger.info(
            "session started: %s (label=%r, model=%s, live_diarize=%s, num_speakers=%s)",
            sd.name, clean_label, self._asr_model_name, live_diarize, self._num_speakers,
        )
        self._notify_state()
        self._notify_sessions()
        return self.state_dict()

    def pause(self) -> dict:
        with self._lock:
            if self._state != self.LIVE:
                return self.state_dict()
            assert self._pipeline is not None
            self._pipeline.pause()
            self._state = self.PAUSED
        self._notify_state()
        return self.state_dict()

    def resume(self) -> dict:
        with self._lock:
            if self._state != self.PAUSED:
                return self.state_dict()
            assert self._pipeline is not None
            self._pipeline.resume()
            self._state = self.LIVE
        self._notify_state()
        return self.state_dict()

    def stop(self) -> dict:
        """Finalize the current session in a background thread. Returns
        immediately (state transitions to STOPPING then FINALIZING)."""
        with self._lock:
            if self._state in (self.IDLE, self.STOPPING, self.FINALIZING):
                return self.state_dict()
            if self._pipeline is None:
                self._state = self.IDLE
                return self.state_dict()
            self._state = self.STOPPING
            pipeline = self._pipeline
            session_dir = self._session_dir
            assert session_dir is not None
            self._finalizing_ids.add(session_dir.name)
        self._notify_state()
        self._notify_sessions()

        threading.Thread(
            target=self._finalize_worker,
            args=(pipeline, session_dir),
            name=f"finalize-{session_dir.name}",
            daemon=True,
        ).start()
        return self.state_dict()

    def _finalize_worker(self, pipeline, session_dir: Path) -> None:
        sid = session_dir.name
        try:
            with self._lock:
                self._state = self.FINALIZING
            self._notify_state()
            logger.info("finalizing session %s", sid)
            transcript: Transcript = pipeline.stop()
            logger.info("finalized %s: %d segments, %d speakers",
                        sid, len(transcript.segments), len(transcript.speakers()))
        except Exception as e:
            logger.exception("finalization failed for %s", sid)
            with self._lock:
                self._error = f"finalization failed: {e}"
        finally:
            with self._lock:
                # Only clear active-session state if it's still us.
                if self._session_dir is not None and self._session_dir.name == sid:
                    self._pipeline = None
                    self._session_dir = None
                    self._session_label = ""
                    self._state = self.IDLE
                self._finalizing_ids.discard(sid)
            self._notify_state()
            self._notify_sessions()

    # --- notifications --------------------------------------------------

    def _notify_state(self) -> None:
        snap = self.state_dict()
        for fn in list(self._state_subscribers):
            try:
                fn(snap)
            except Exception:
                logger.exception("state subscriber raised")

    def _notify_sessions(self) -> None:
        snap = self.list_sessions()
        for fn in list(self._sessions_subscribers):
            try:
                fn(snap)
            except Exception:
                logger.exception("sessions subscriber raised")
