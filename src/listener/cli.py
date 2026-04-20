"""CLI entry point: `listener live | serve | transcribe`.

  listener live          → always-on web UI; idle by default; click "New
                            Session" in the browser to start recording.
                            Add --auto-start (with --label) to begin a
                            session immediately at launch (legacy behavior).
  listener serve         → alias for `listener live` with no auto-start.
  listener transcribe X  → batch-process a file.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from pathlib import Path

import typer
import uvicorn
from rich.console import Console

from .config import MODELS_DIR, load
from .web import SessionManager, create_app, make_hub

app = typer.Typer(add_completion=False, help="Speaker-diarized transcription, live or batch.")
console = Console()


class AsrModel(str, Enum):
    """Whisper ggml variants we ship in models/whisper-cpp/."""
    small = "small"
    medium = "medium"
    large_v3 = "large-v3"


def _resolve_asr_model(choice: AsrModel | None, default: Path) -> Path:
    if choice is None:
        return default
    path = MODELS_DIR / "whisper-cpp" / f"ggml-{choice.value}.bin"
    if not path.exists():
        raise typer.BadParameter(
            f"model file not found: {path}\n"
            f"Run scripts/download_models.sh to fetch it."
        )
    return path


def _make_session_dir(settings, label: str) -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    name = f"{stamp}_{label}" if label else stamp
    p = settings.sessions_dir / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def _serve(
    *,
    host: str | None,
    port: int | None,
    open_browser: bool,
    auto_start_label: str | None = None,
    auto_start_model: AsrModel | None = None,
    auto_start_live_diarize: bool = False,
) -> None:
    """Common server entrypoint used by both `live` and `serve` commands."""
    import logging
    import threading
    import webbrowser

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
    )
    for noisy in ("uvicorn", "uvicorn.access", "watchfiles"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    settings = load()
    if auto_start_model is not None:
        settings.whisper_live_model = _resolve_asr_model(
            auto_start_model, settings.whisper_live_model,
        )

    manager = SessionManager(settings)
    hub = make_hub()
    web_app = create_app(manager=manager, hub=hub)

    bind_host = host or settings.web_host
    bind_port = port or settings.web_port
    url = f"http://{bind_host}:{bind_port}/"
    console.print(f"[bold]Listener[/bold] UI at [cyan]{url}[/cyan]")
    console.print(f"[dim]Sessions:[/dim] {settings.sessions_dir}")
    console.print(f"[dim]Default ASR model:[/dim] {settings.whisper_live_model.name}")
    console.print("[dim]Press Ctrl-C to quit.[/dim]")

    # Optional auto-start (legacy "one-shot" mode).
    if auto_start_label is not None:
        def _kick_off():
            try:
                manager.start(
                    label=auto_start_label,
                    asr_model=(auto_start_model.value if auto_start_model else None),
                    live_diarize=auto_start_live_diarize,
                )
                console.print(
                    f"[green]●[/green] Auto-started session: {auto_start_label!r}"
                )
            except Exception as e:
                console.print(f"[red]Auto-start failed:[/red] {e}")
        threading.Timer(0.3, _kick_off).start()

    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    config = uvicorn.Config(
        web_app, host=bind_host, port=bind_port, log_level="warning",
    )
    server = uvicorn.Server(config)
    try:
        server.run()
    finally:
        console.print("\n[yellow]Shutting down...[/yellow]")
        hub.shutdown()
        # If a session is live or paused, finalize it so we don't lose audio.
        st = manager.state_dict()
        if st["state"] in ("live", "paused", "starting"):
            console.print(
                f"[yellow]Finalizing in-progress session {st['session_id']}...[/yellow]"
            )
            try:
                manager.stop()
                # Wait briefly for the finalize thread to flush.
                import time
                deadline = time.time() + 60
                while manager.state_dict()["state"] not in ("idle",) and time.time() < deadline:
                    time.sleep(0.5)
            except Exception as e:
                console.print(f"[red]Finalize error:[/red] {e}")
        console.print("[green]✓[/green] bye")


@app.command()
def live(
    label: str = typer.Option(
        None, "--label",
        help="If provided with --auto-start, immediately start a session with this label.",
    ),
    host: str = typer.Option(None, help="Override web host."),
    port: int = typer.Option(None, help="Override web port."),
    open_browser: bool = typer.Option(
        True, "--open/--no-open", help="Open the web UI in the default browser.",
    ),
    asr_model: AsrModel = typer.Option(
        None, "--asr-model", "-m",
        help="Default Whisper model. Used when auto-starting; otherwise the UI "
             "lets you pick per session. small (fast), medium (better), "
             "large-v3 (best, ~2× slower).",
        case_sensitive=False,
    ),
    live_diarize: bool = typer.Option(
        False, "--live-diarize/--no-live-diarize",
        help="Run speaker diarization live (slower, can drop audio under load). "
             "Default OFF — transcription stays at realtime and diarization runs "
             "on the archived audio when you stop.",
    ),
    auto_start: bool = typer.Option(
        False, "--auto-start/--no-auto-start",
        help="Begin a session as soon as the server starts (requires --label). "
             "Useful for scripts; the UI flow doesn't need this.",
    ),
):
    """Run the always-on Listener web UI. Manage sessions in the browser."""
    if auto_start and not label:
        raise typer.BadParameter("--auto-start requires --label")
    _serve(
        host=host,
        port=port,
        open_browser=open_browser,
        auto_start_label=(label if auto_start else None),
        auto_start_model=(asr_model if auto_start else asr_model),  # default for UI too
        auto_start_live_diarize=live_diarize,
    )


@app.command()
def serve(
    host: str = typer.Option(None),
    port: int = typer.Option(None),
    open_browser: bool = typer.Option(
        True, "--open/--no-open", help="Open the web UI in the default browser.",
    ),
):
    """Serve the web UI for browsing past sessions and starting new ones."""
    _serve(host=host, port=port, open_browser=open_browser)


@app.command()
def transcribe(
    audio: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    label: str = typer.Option("", help="Session label."),
    speakers: int = typer.Option(
        None, "--speakers", "-n",
        help="Exact number of speakers (helps clustering when known).",
    ),
    asr_model: AsrModel = typer.Option(
        None, "--asr-model", "-m",
        help="Whisper model override (default: large-v3 for batch).",
        case_sensitive=False,
    ),
    no_forced_align: bool = typer.Option(
        False, "--no-forced-align",
        help="Skip wav2vec2 forced alignment (faster but coarser word timestamps).",
    ),
):
    """Batch-transcribe an audio file: diarize + ASR → labeled transcript."""
    from .pipeline.batch import run_batch

    settings = load()
    settings.whisper_batch_model = _resolve_asr_model(asr_model, settings.whisper_batch_model)
    if no_forced_align:
        settings.forced_align_enabled = False
    sd = _make_session_dir(settings, label or audio.stem)
    console.print(f"[bold]Session:[/bold] {sd}")
    run_batch(audio, settings, sd, label=label, num_speakers=speakers)


if __name__ == "__main__":
    app()
