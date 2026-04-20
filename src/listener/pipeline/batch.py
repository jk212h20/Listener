"""Batch pipeline: file in, complete Transcript out.

Steps:
  1. Load full audio (FileSource.load_full → mono float32 @ 16 kHz)
  2. Diarize (BatchDiarizer / pyannote 3.1)
  3. ASR with word timestamps (WhisperCppASR / large-v3)
  4. Normalize speaker labels (SPEAKER_00 → "Speaker 1", in order of first appearance)
  5. Align (turns × words → Segments)
  6. Write all output formats + copy source audio into session dir
"""
from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

from rich.console import Console

from ..audio import FileSource
from ..config import Settings
from ..output import Transcript, write_all
from .align import align, smooth_turns

console = Console()


def run_batch(
    audio_path: Path,
    settings: Settings,
    session_dir: Path,
    label: str = "",
    num_speakers: int | None = None,
) -> tuple[Transcript, Path]:
    """Process audio_path, write a session dir, return (transcript, session_dir).

    `session_dir` is created/owned by the caller (CLI usually).
    """
    # Lazy imports — these pull torch + pyannote and are slow.
    from ..asr import WhisperCppASR
    from ..diarize import BatchDiarizer

    audio_path = Path(audio_path)
    session_dir = Path(session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"[dim]Loading audio:[/dim] {audio_path}")
    src = FileSource(audio_path, sample_rate=settings.sample_rate)
    audio = src.load_full()
    duration = len(audio) / settings.sample_rate
    console.print(f"  duration: {duration:.1f}s, samples: {len(audio):,}")

    console.print("[dim]Loading diarization model (pyannote 3.1)...[/dim]")
    diarizer = BatchDiarizer(
        pipeline_config=settings.pyannote_pipeline_config,
        segmentation_model=settings.pyannote_segmentation,
        embedding_model=settings.pyannote_embedding,
    )
    diarizer.load()

    console.print("[dim]Diarizing...[/dim]")
    raw_turns = diarizer.diarize(audio, settings.sample_rate, num_speakers=num_speakers)

    # Extract one mean embedding per raw cluster while we still know
    # the raw → display label mapping. Used for sigils + profile matching.
    # Failures are non-fatal: sigils fall back to label-hashing.
    raw_embeddings: dict = {}
    try:
        from ..diarize import SpeakerEmbedder
        embedder = SpeakerEmbedder(settings.pyannote_embedding)
        raw_embeddings = embedder.embed_clusters(
            audio, settings.sample_rate, raw_turns,
        )
        console.print(f"  embedded {len(raw_embeddings)} speaker(s)")
    except Exception as e:
        console.print(f"  [yellow]embedding extraction failed ({e})[/yellow]")

    # Cross-session profile matching (M4c). Replaces accepted raw labels
    # with the matched profile names BEFORE numbering kicks in.
    named_turns = raw_turns
    if raw_embeddings:
        try:
            from ..diarize import (
                ProfileMatcher,
                ProfileStore,
                apply_matches,
            )
            store = ProfileStore(settings.profiles_path)
            matcher = ProfileMatcher(
                store, embedder=embedder,
                match_threshold=settings.profile_match_threshold,
                margin=settings.profile_match_margin,
            )
            decisions = matcher.match_clusters(raw_embeddings)
            named_turns = apply_matches(raw_turns, decisions)
            matched = [d for d in decisions.values() if d.accepted]
            if matched:
                names = ", ".join(
                    f"{d.profile_name}(sim={d.similarity:.2f})" for d in matched
                )
                console.print(f"  matched profiles: {names}")
        except Exception as e:
            console.print(f"  [yellow]profile matching failed ({e})[/yellow]")

    from ..diarize import normalize_preserving_names
    turns = normalize_preserving_names(named_turns)
    # Build raw → display map by walking raw_turns and turns in lockstep:
    # they have identical length/order; we want the first display label
    # encountered for each raw cluster id.
    final_map: dict[str, str] = {}
    for (_rs, _re, raw), (_ds, _de, disp) in zip(raw_turns, turns):
        final_map.setdefault(raw, disp)
    embeddings = {final_map[k]: v for k, v in raw_embeddings.items()
                   if k in final_map}

    turns = smooth_turns(
        turns,
        min_turn_seconds=settings.align_min_turn_seconds,
        merge_gap_seconds=settings.align_merge_gap_seconds,
    )
    n_speakers = len({t[2] for t in turns})
    console.print(f"  {len(turns)} turns (after smoothing), {n_speakers} speakers")

    console.print(f"[dim]Loading ASR model:[/dim] {settings.whisper_batch_model.name}")
    asr = WhisperCppASR(
        model_path=settings.whisper_batch_model,
        threads=settings.whisper_threads,
        language=settings.whisper_language,
    )
    asr.load()

    console.print("[dim]Transcribing...[/dim]")
    words = asr.transcribe(audio, sample_rate=settings.sample_rate)
    console.print(f"  {len(words)} words")

    if settings.forced_align_enabled and settings.wav2vec2_model.exists():
        from ..asr import ForcedAligner
        console.print("[dim]Refining word timestamps (forced alignment)...[/dim]")
        try:
            aligner = ForcedAligner(settings.wav2vec2_model)
            aligner.load()
            refined = aligner.align(audio, settings.sample_rate, words)
            n_changed = sum(
                1 for o, r in zip(words, refined)
                if (o.start, o.end) != (r.start, r.end)
            )
            words = refined
            console.print(f"  refined {n_changed}/{len(words)} word timestamps")
        except Exception as e:
            console.print(f"  [yellow]forced alignment failed ({e}); using whisper timestamps[/yellow]")
    elif settings.forced_align_enabled:
        console.print(
            f"  [yellow]wav2vec2 model not found at {settings.wav2vec2_model}; "
            f"skipping forced alignment[/yellow]"
        )

    console.print("[dim]Aligning words → speakers...[/dim]")
    segments = align(
        words,
        turns,
        snap_gap_seconds=settings.align_snap_gap_seconds,
        snap_window_seconds=settings.align_snap_window_seconds,
    )

    transcript = Transcript(
        segments=segments,
        started_at=datetime.now(),
        sample_rate=settings.sample_rate,
        label=label,
    )

    # Archive source audio next to transcripts.
    archive_path = session_dir / "audio.wav"
    if audio_path.suffix.lower() == ".wav" and not archive_path.exists():
        shutil.copy2(audio_path, archive_path)
    elif not archive_path.exists():
        # Re-encode non-wav inputs to a 16 kHz mono wav for the archive.
        import soundfile as sf
        sf.write(str(archive_path), audio, settings.sample_rate, subtype="PCM_16")

    paths = write_all(transcript, session_dir, embeddings=embeddings)
    console.print(f"[green]✓[/green] Session: {session_dir}")
    for fmt, p in paths.items():
        console.print(f"    {fmt:>5}  {p.name}")
    return transcript, session_dir
