"""FastAPI app: serves the UI at / and a WebSocket at /stream.

Stateful, always-on server. The CLI constructs a SessionManager, attaches
it to the app, and runs uvicorn. The UI calls REST endpoints to start /
pause / resume / stop sessions and to browse / download past sessions.

WebSocket message types broadcast to clients:
  - {type:"state",        ...}   manager state snapshot (idle/live/etc.)
  - {type:"sessions",     items}    list of saved sessions (newest first)
  - {type:"level",        rms,peak,t}                live mic meter
  - {type:"active",       speakers,t}                live speakers
  - {type:"words",        speaker,words,t}           per ASR job
  - {type:"segment",      segment}                   finalized segment
  - {type:"toast",        kind,text}                 transient UI feedback
"""
from __future__ import annotations

import asyncio
import json
import logging
import platform
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from starlette.requests import Request

from ..output import Segment
from .sessions import SessionManager

logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent
templates = Jinja2Templates(directory=str(WEB_DIR / "templates"))


# --- Hub: bridges sync pipeline + manager events to async WS clients -----


class _Hub:
    LEVEL_QUEUE_BUDGET = 8

    def __init__(self):
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._client_queues: list[asyncio.Queue] = []
        # Replayed on connect so a fresh client knows current state + history.
        self._latest_state: dict[str, Any] = {}
        self._latest_sessions: list[dict] = []
        self._segments_so_far: list[Segment] = []
        self._active_session_id: Optional[str] = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def shutdown(self) -> None:
        self._loop = None

    def _schedule(self, fn, *args) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(fn, *args)
        except RuntimeError:
            pass

    # --- ingestion (called from worker threads) ----------------------

    def push_state(self, snap: dict) -> None:
        self._schedule(self._broadcast_state, snap)

    def push_sessions(self, items: list[dict]) -> None:
        self._schedule(self._broadcast_sessions, items)

    def push_segment(self, seg: Segment) -> None:
        self._schedule(self._broadcast_segment, seg)

    def push_level(self, rms: float, peak: float, t: float) -> None:
        msg = json.dumps({"type": "level", "rms": rms, "peak": peak, "t": t})
        self._schedule(self._broadcast_realtime, msg)

    def push_active(self, speakers: list[str], t: float) -> None:
        msg = json.dumps({"type": "active", "speakers": speakers, "t": t})
        self._schedule(self._broadcast_realtime, msg)

    def push_words(self, words: list[dict], speaker: str, t: float) -> None:
        msg = json.dumps({
            "type": "words", "speaker": speaker, "words": words, "t": t,
        })
        self._schedule(self._broadcast_realtime, msg)

    def push_toast(self, kind: str, text: str) -> None:
        """Broadcast a transient UI message. kind: 'info'|'success'|'error'."""
        msg = json.dumps({"type": "toast", "kind": kind, "text": text})
        self._schedule(self._broadcast_raw, msg)

    # --- loop-thread internals ---------------------------------------

    def _broadcast_state(self, snap: dict) -> None:
        # Reset segment history when active session changes.
        new_active = snap.get("session_id")
        if new_active != self._active_session_id:
            self._segments_so_far.clear()
            self._active_session_id = new_active
        self._latest_state = snap
        self._broadcast_raw(json.dumps({"type": "state", **snap}))

    def _broadcast_sessions(self, items: list[dict]) -> None:
        self._latest_sessions = items
        self._broadcast_raw(json.dumps({"type": "sessions", "items": items}))

    def _broadcast_segment(self, seg: Segment) -> None:
        self._segments_so_far.append(seg)
        self._broadcast_raw(json.dumps({
            "type": "segment", "segment": asdict(seg),
        }))

    def _broadcast_realtime(self, msg: str) -> None:
        # High-frequency: drop oldest if a client lags.
        for q in list(self._client_queues):
            if q.full():
                try: q.get_nowait()
                except asyncio.QueueEmpty: pass
            try: q.put_nowait(msg)
            except asyncio.QueueFull: pass

    def _broadcast_raw(self, msg: str) -> None:
        # Reliable: try to enqueue, log if the queue is full.
        for q in list(self._client_queues):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                logger.warning("dropping message for slow client")

    async def add_client(self, ws: WebSocket) -> None:
        q: asyncio.Queue = asyncio.Queue(maxsize=128)
        self._client_queues.append(q)
        try:
            # Replay snapshot.
            await ws.send_text(json.dumps({"type": "state", **self._latest_state}))
            await ws.send_text(json.dumps({"type": "sessions", "items": self._latest_sessions}))
            for seg in self._segments_so_far:
                await ws.send_text(json.dumps({
                    "type": "segment", "segment": asdict(seg),
                }))
            while True:
                msg = await q.get()
                await ws.send_text(msg)
        except WebSocketDisconnect:
            pass
        except Exception:
            logger.exception("ws client error")
        finally:
            if q in self._client_queues:
                self._client_queues.remove(q)


def make_hub() -> _Hub:
    return _Hub()


# --- Request bodies -----------------------------------------------------


class EnrollBody(BaseModel):
    session_id: str
    speaker_label: str
    name: str


class RenameProfileBody(BaseModel):
    name: str


class StartBody(BaseModel):
    label: str = ""
    asr_model: Optional[str] = None       # 'small' | 'medium' | 'large-v3'
    live_diarize: bool = False
    # Optional speaker-count prior. When set, the post-stop pyannote pass
    # is told exactly how many speakers to find — prevents phantom-speaker
    # artifacts from blank-audio / breath segments.
    num_speakers: Optional[int] = None


# --- App factory --------------------------------------------------------


def _open_in_finder(path: Path) -> None:
    """Best-effort 'reveal in file manager' for the current OS."""
    try:
        if platform.system() == "Darwin":
            subprocess.Popen(["open", "-R", str(path)])
        elif platform.system() == "Windows":
            subprocess.Popen(["explorer", "/select,", str(path)])
        else:  # Linux
            subprocess.Popen(["xdg-open", str(path.parent)])
    except Exception:
        logger.exception("failed to open %s in finder", path)


def create_app(manager: SessionManager, hub: _Hub | None = None) -> FastAPI:
    app = FastAPI(title="Listener")
    app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")

    if hub is None:
        hub = _Hub()
    app.state.hub = hub
    app.state.manager = manager

    # Wire manager → hub broadcasts.
    manager.on_state(hub.push_state)
    manager.on_sessions(hub.push_sessions)
    manager.on_pipeline_segment(hub.push_segment)
    manager.on_pipeline_level(hub.push_level)
    manager.on_pipeline_active(hub.push_active)
    manager.on_pipeline_words(hub.push_words)

    @app.on_event("startup")
    async def _bind_loop():
        hub.bind_loop(asyncio.get_running_loop())
        # Seed clients with current state + sessions at startup so reconnects
        # immediately show the right thing.
        hub.push_state(manager.state_dict())
        hub.push_sessions(manager.list_sessions())
        # Heartbeat: push a tiny no-op message every few seconds so WS
        # connections don't get dropped by intermediaries during long
        # server-side work (e.g. pyannote finalization).
        async def _heartbeat():
            while True:
                try:
                    hub._broadcast_raw('{"type":"ping"}')
                except Exception:
                    pass
                await asyncio.sleep(10)
        asyncio.create_task(_heartbeat())

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request):
        return templates.TemplateResponse(
            request, "index.html", {"live": True}
        )

    # --- REST API ---------------------------------------------------

    @app.get("/api/state")
    async def get_state():
        return JSONResponse(manager.state_dict())

    @app.get("/api/sessions")
    async def get_sessions():
        return JSONResponse({"items": manager.list_sessions()})

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str):
        d = manager.session_detail(session_id)
        if d is None:
            raise HTTPException(404, "session not found")
        return JSONResponse(d)

    @app.get("/api/sessions/{session_id}/files/{filename}")
    async def get_session_file(session_id: str, filename: str):
        p = manager.file_path(session_id, filename)
        if p is None:
            raise HTTPException(404, "file not found")
        # WAV streamed inline; everything else triggers a download.
        media = "application/octet-stream"
        if filename.endswith(".txt"):  media = "text/plain; charset=utf-8"
        elif filename.endswith(".json"): media = "application/json"
        elif filename.endswith(".vtt"):  media = "text/vtt"
        elif filename.endswith(".srt"):  media = "application/x-subrip"
        elif filename.endswith(".wav"):  media = "audio/wav"
        return FileResponse(p, media_type=media, filename=filename)

    @app.post("/api/sessions/{session_id}/reveal")
    async def reveal_session(session_id: str):
        d = manager.session_dir(session_id)
        if d is None:
            raise HTTPException(404, "session not found")
        _open_in_finder(d)
        return JSONResponse({"ok": True})

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str):
        try:
            ok = manager.delete_session(session_id)
        except RuntimeError as e:
            raise HTTPException(409, str(e))
        if not ok:
            raise HTTPException(404, "session not found")
        return JSONResponse({"ok": True})

    # --- Profiles (M4c) -----------------------------------------------

    @app.get("/api/profiles")
    async def list_profiles():
        # Strip embeddings from the response — they're large and the UI
        # never needs the raw vector.
        out = []
        for p in manager.list_profiles():
            p = dict(p)
            p.pop("embedding", None)
            p.pop("history", None)
            out.append(p)
        return JSONResponse({"items": out})

    @app.post("/api/profiles/from-session")
    async def enroll_profile(body: EnrollBody):
        try:
            prof = manager.enroll_profile_from_session(
                body.session_id, body.speaker_label, body.name,
            )
        except FileNotFoundError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception as e:
            logger.exception("enrollment failed")
            raise HTTPException(500, str(e))
        prof.pop("embedding", None)
        prof.pop("history", None)
        return JSONResponse(prof)

    @app.patch("/api/profiles/{profile_id}")
    async def rename_profile(profile_id: str, body: RenameProfileBody):
        ok = manager.rename_profile(profile_id, body.name)
        if not ok:
            raise HTTPException(404, "profile not found or invalid name")
        return JSONResponse({"ok": True})

    @app.delete("/api/profiles/{profile_id}")
    async def delete_profile(profile_id: str):
        ok = manager.delete_profile(profile_id)
        if not ok:
            raise HTTPException(404, "profile not found")
        return JSONResponse({"ok": True})

    # --- Pipeline control -------------------------------------------

    @app.post("/api/control/start")
    async def control_start(body: StartBody):
        try:
            return JSONResponse(manager.start(
                label=body.label,
                asr_model=body.asr_model,
                live_diarize=body.live_diarize,
                num_speakers=body.num_speakers,
            ))
        except FileNotFoundError as e:
            raise HTTPException(400, f"model not found: {e}")
        except RuntimeError as e:
            raise HTTPException(409, str(e))
        except Exception as e:
            logger.exception("start failed")
            raise HTTPException(500, str(e))

    @app.post("/api/control/pause")
    async def control_pause():
        return JSONResponse(manager.pause())

    @app.post("/api/control/resume")
    async def control_resume():
        return JSONResponse(manager.resume())

    @app.post("/api/control/stop")
    async def control_stop():
        snap = manager.stop()
        hub.push_toast("info", "Stopping session — transcripts will be ready in a few seconds.")
        return JSONResponse(snap)

    @app.websocket("/stream")
    async def stream(ws: WebSocket):
        await ws.accept()
        await hub.add_client(ws)

    return app
