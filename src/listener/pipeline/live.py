"""Live pipeline: mic stream → incremental Segments via callbacks.

Two modes:

  ``live_diarize=False`` (default, fast)
      MicCaptureSource feeds audio directly to: archiver, level meter,
      and the ASR worker. NO diart in the live path. Live segments use
      a placeholder "Speaker ?" label. On stop() we run pyannote 3.1
      over the archived `audio.wav` to produce real speaker labels and
      re-align everything before writing the final transcript.

  ``live_diarize=True`` (legacy)
      StreamDiarizer (diart) owns the mic + emits per-step annotations.
      Live segments get speaker labels in real time, but diart's CPU load
      causes audio drops + increasing lag.

In both modes:
  - on_segment / on_level / on_active / on_words callbacks fire from worker
    threads; UI bridges them onto the asyncio loop.
  - Final transcript is always written via `output.write_all`.
"""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from ..audio import WavArchiver
from ..config import Settings
from ..output import Segment, Transcript, write_all
from ..diarize import normalize_preserving_names
from .align import align, normalize_speaker_labels, smooth_turns

logger = logging.getLogger(__name__)


class LivePipeline:
    def __init__(
        self,
        settings: Settings,
        session_dir: Path,
        label: str = "",
        live_diarize: bool = False,
        num_speakers: int | None = None,
    ):
        self.settings = settings
        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.label = label
        self.live_diarize = bool(live_diarize)
        # Optional speaker-count prior used by post-stop pyannote (when
        # live_diarize=False). Passed through to BatchDiarizer.diarize().
        self.num_speakers = int(num_speakers) if num_speakers else None

        self.transcript = Transcript(
            label=label,
            sample_rate=settings.sample_rate,
            started_at=datetime.now(),
        )

        # Subscribers (called from worker threads — use threadsafe bridges).
        self._segment_callbacks: list[Callable[[Segment], None]] = []
        self._level_callbacks: list[Callable[[float, float, float], None]] = []
        self._active_callbacks: list[Callable[[list[str], float], None]] = []
        self._words_callbacks: list[Callable[[list[dict], str, float], None]] = []

        # Internal state
        self._diarizer = None       # StreamDiarizer when live_diarize=True
        self._mic = None            # MicCaptureSource when live_diarize=False
        self._archiver: WavArchiver | None = None
        self._asr = None
        self._asr_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="listener-asr"
        )
        self._t0 = time.monotonic()  # session-relative wall clock origin
        self._chunk_count = 0

        self._lock = threading.Lock()
        self._asr_buffer = np.zeros(0, dtype=np.float32)
        self._buffer_start_time = 0.0       # seconds-from-session of buffer[0]
        self._next_segment_id = 0
        self._all_words: list = []          # cumulative Word list
        self._all_raw_turns: list[tuple[float, float, str]] = []
        # Per-speaker mean embeddings produced in _post_diarize, keyed by
        # the *display* label ("Speaker 1"). Empty until finalize.
        self._speaker_embeddings: dict = {}
        self._latest_annotation = None
        self._stopped = False
        self._paused = False
        self._asr_in_flight = False

    # --- public surface ---------------------------------------------------

    @property
    def paused(self) -> bool:
        return self._paused

    def pause(self) -> None:
        """Drop incoming audio (no archive write, no ASR feed, no level
        emission) until resume() is called. The mic itself keeps running so
        sounddevice doesn't have to re-open the device."""
        if self._stopped or self._paused:
            return
        with self._lock:
            self._paused = True
            # Discard any partially-buffered audio so resume starts clean.
            self._asr_buffer = np.zeros(0, dtype=np.float32)
        logger.info("pipeline paused")

    def resume(self) -> None:
        """Resume capturing audio. The buffer start clock is re-anchored to
        ‘now’ so transcribed words land at correct session-relative times."""
        if self._stopped or not self._paused:
            return
        with self._lock:
            self._paused = False
            # Anchor the next ASR buffer to the current session-relative
            # wall time so words show up at the right place in the transcript.
            self._buffer_start_time = time.monotonic() - self._t0
        logger.info("pipeline resumed")

    def on_segment(self, callback: Callable[[Segment], None]) -> None:
        self._segment_callbacks.append(callback)

    def on_level(self, callback: Callable[[float, float, float], None]) -> None:
        """callback(rms, peak, t_seconds_from_session_start)"""
        self._level_callbacks.append(callback)

    def on_active(self, callback: Callable[[list[str], float], None]) -> None:
        """callback(active_speaker_labels, t_seconds_from_session_start)"""
        self._active_callbacks.append(callback)

    def on_words(self, callback: Callable[[list[dict], str, float], None]) -> None:
        """callback(words, speaker, audio_start_time) per ASR job.

        words is a list of {start, end, text} dicts (session-relative times).
        """
        self._words_callbacks.append(callback)

    def start(self) -> None:
        from ..asr import WhisperCppASR
        from ..audio import MicCaptureSource

        s = self.settings

        # Load ASR model (this is the slow step: ~1-2s for small model).
        logger.info("loading ASR model: %s", s.whisper_live_model.name)
        self._asr = WhisperCppASR(
            model_path=s.whisper_live_model,
            threads=s.whisper_threads,
            language=s.whisper_language,
        )
        self._asr.load()

        if self.live_diarize:
            from ..diarize import StreamDiarizer

            logger.info("starting diart streaming diarization")
            self._diarizer = StreamDiarizer(
                segmentation_model=s.pyannote_segmentation,
                embedding_model=s.pyannote_embedding,
                step_seconds=s.diart_step_seconds,
                latency_seconds=s.diart_latency_seconds,
                sample_rate=s.sample_rate,
            )
            self._diarizer.on_annotation(self._on_annotation)
            self._diarizer.start()
            if self._diarizer.sample_rate != s.sample_rate:
                logger.warning("session sample_rate updated to %d",
                               self._diarizer.sample_rate)
                self.transcript.sample_rate = self._diarizer.sample_rate

            # Open the archiver AFTER diart so the wav matches diart's rate.
            self._archiver = WavArchiver(
                self.session_dir / "audio.wav",
                sample_rate=self.transcript.sample_rate,
                channels=1,
            ).__enter__()
            self._diarizer.audio_observable.subscribe(on_next=self._on_audio_chunk)
        else:
            logger.info("starting mic-only capture (diarization deferred to stop)")
            self._mic = MicCaptureSource(
                sample_rate=s.sample_rate,
                chunk_seconds=s.diart_step_seconds,  # same block cadence
            )
            if self._mic.sample_rate != s.sample_rate:
                logger.warning("session sample_rate updated to %d (mic native)",
                               self._mic.sample_rate)
                self.transcript.sample_rate = self._mic.sample_rate

            self._archiver = WavArchiver(
                self.session_dir / "audio.wav",
                sample_rate=self.transcript.sample_rate,
                channels=1,
            ).__enter__()
            self._mic.subscribe(self._on_audio_chunk)
            self._mic.start()

    def stop(self) -> Transcript:
        """Stop streaming, finalize transcript, write all formats."""
        if self._stopped:
            return self.transcript
        self._stopped = True

        logger.info("stopping live pipeline")
        if self._diarizer is not None:
            self._diarizer.stop()
        if self._mic is not None:
            self._mic.stop()
        # Wait for any in-flight ASR job to finish.
        self._asr_executor.shutdown(wait=True)
        if self._archiver is not None:
            self._archiver.close()
            self._archiver = None

        # Refine word timestamps with wav2vec2 forced alignment (M4b).
        # Done BEFORE post-diarization so the subsequent align() uses
        # tightened word times when matching against speaker turns.
        if (self.settings.forced_align_enabled
                and self.settings.wav2vec2_model.exists()):
            try:
                self._post_align()
            except Exception:
                logger.exception("forced alignment failed; "
                                 "using whisper timestamps")

        # If we didn't run live diarization, run pyannote 3.1 over the
        # archived audio now to produce real speaker labels.
        if not self.live_diarize:
            try:
                self._post_diarize()
            except Exception:
                logger.exception("post-stop diarization failed; "
                                 "saving with placeholder labels")

        # Final batch-quality re-pass: re-align the full word list against the
        # complete turn history, replacing the incremental segments.
        # Use the name-preserving normalizer so any profile names assigned
        # in _post_diarize survive (only raw SPEAKER_NN labels get the
        # 'Speaker N' treatment).
        with self._lock:
            words = sorted(self._all_words, key=lambda w: w.start)
            turns = normalize_preserving_names(self._all_raw_turns)
            turns = smooth_turns(
                turns,
                min_turn_seconds=self.settings.align_min_turn_seconds,
                merge_gap_seconds=self.settings.align_merge_gap_seconds,
            )
            final_segments = align(
                words,
                turns,
                snap_gap_seconds=self.settings.align_snap_gap_seconds,
                snap_window_seconds=self.settings.align_snap_window_seconds,
            ) if words else []
        self.transcript.segments = final_segments

        paths = write_all(
            self.transcript, self.session_dir,
            embeddings=self._speaker_embeddings or None,
        )
        logger.info("wrote session: %s", self.session_dir)
        for fmt, p in paths.items():
            logger.info("  %s -> %s", fmt, p.name)
        return self.transcript

    def _post_align(self) -> None:
        """Run wav2vec2 forced alignment over the archived audio to refine
        word timestamps. Updates ``self._all_words`` in place."""
        from ..asr import ForcedAligner
        from ..audio import FileSource

        wav = self.session_dir / "audio.wav"
        if not wav.exists() or wav.stat().st_size < 1024:
            return
        with self._lock:
            words = list(self._all_words)
        if not words:
            return

        sr = self.transcript.sample_rate
        if sr != 16_000:
            logger.warning("forced alignment skipped: sample_rate=%d", sr)
            return
        logger.info("post-stop forced alignment: loading %s", wav.name)
        audio = FileSource(wav, sample_rate=sr).load_full()
        aligner = ForcedAligner(self.settings.wav2vec2_model)
        aligner.load()
        refined = aligner.align(audio, sr, words)
        n_changed = sum(
            1 for o, r in zip(words, refined)
            if (o.start, o.end) != (r.start, r.end)
        )
        with self._lock:
            self._all_words = refined
        logger.info("post-stop forced alignment: refined %d/%d words",
                    n_changed, len(words))

    def _post_diarize(self) -> None:
        """Run batch pyannote over the archived wav and store raw turns.

        Called from stop() when live_diarize=False. Updates
        ``self._all_raw_turns`` so the subsequent align() uses real labels.
        """
        from ..audio import FileSource
        from ..diarize import BatchDiarizer

        wav = self.session_dir / "audio.wav"
        if not wav.exists() or wav.stat().st_size < 1024:
            logger.warning("no archived audio to diarize at %s", wav)
            return

        sr = self.transcript.sample_rate
        logger.info("post-stop diarization: loading %s", wav.name)
        audio = FileSource(wav, sample_rate=sr).load_full()
        duration = len(audio) / sr
        logger.info("post-stop diarization: pyannote on %.1fs of audio", duration)

        diarizer = BatchDiarizer(
            pipeline_config=self.settings.pyannote_pipeline_config,
            segmentation_model=self.settings.pyannote_segmentation,
            embedding_model=self.settings.pyannote_embedding,
        )
        diarizer.load()
        if self.num_speakers:
            logger.info("post-stop diarization: num_speakers=%d (user-supplied)",
                        self.num_speakers)
        raw_turns = diarizer.diarize(audio, sr, num_speakers=self.num_speakers)

        # Extract per-cluster voice embeddings while we still have audio
        # in memory. Used for sigils + cross-session profile matching.
        raw_emb: dict = {}
        embedder = None
        try:
            from ..diarize import SpeakerEmbedder
            embedder = SpeakerEmbedder(self.settings.pyannote_embedding)
            raw_emb = embedder.embed_clusters(audio, sr, raw_turns)
            logger.info("post-stop embedding: %d speaker(s)", len(raw_emb))
        except Exception:
            logger.exception("post-stop embedding failed; sigils will use hash fallback")

        # Match clusters against enrolled profiles (M4c). Replaces accepted
        # raw labels with profile names; un-accepted clusters keep their
        # SPEAKER_NN labels (which the normalizer turns into 'Speaker N').
        named_turns = raw_turns
        if raw_emb:
            try:
                from ..diarize import (
                    ProfileMatcher,
                    ProfileStore,
                    apply_matches,
                )
                store = ProfileStore(self.settings.profiles_path)
                matcher = ProfileMatcher(
                    store, embedder=embedder,
                    match_threshold=self.settings.profile_match_threshold,
                    margin=self.settings.profile_match_margin,
                )
                decisions = matcher.match_clusters(raw_emb)
                named_turns = apply_matches(raw_turns, decisions)
                matched = [d for d in decisions.values() if d.accepted]
                if matched:
                    logger.info(
                        "matched profiles: %s",
                        ", ".join(f"{d.profile_name}({d.similarity:.2f})"
                                   for d in matched),
                    )
            except Exception:
                logger.exception("profile matching failed")

        # Re-key embeddings to the *post-match* display labels by walking
        # raw_turns and named_turns in lockstep.
        from ..diarize import normalize_preserving_names
        display_turns = normalize_preserving_names(named_turns)
        final_map: dict[str, str] = {}
        for (_rs, _re, raw), (_ds, _de, disp) in zip(raw_turns, display_turns):
            final_map.setdefault(raw, disp)
        embeddings = {final_map[k]: v for k, v in raw_emb.items()
                       if k in final_map}

        with self._lock:
            # Store the *named* raw turns so the final align() picks up
            # profile names. normalize_speaker_labels in stop() leaves
            # named labels alone (it only renumbers SPEAKER_NN-style ones)
            # — but it's not aware of names; use display_turns instead so
            # downstream alignment sees stable labels.
            self._all_raw_turns = display_turns
            self._speaker_embeddings = embeddings
        logger.info("post-stop diarization: %d turns", len(display_turns))

    # --- internal handlers ------------------------------------------------

    def _on_audio_chunk(self, chunk) -> None:
        """Called for each mic block from either MicCaptureSource (1-D) or
        diart's Rx observable (channels-first, shape (1, N)).
        """
        if self._stopped:
            return
        if self._paused:
            # Emit a zero level reading once in a while so the UI meter shows
            # the pause as silence rather than a frozen last value.
            self._chunk_count += 1
            if self._chunk_count % 4 == 0:
                t_now = time.monotonic() - self._t0
                for cb in self._level_callbacks:
                    try:
                        cb(0.0, 0.0, t_now)
                    except Exception:
                        logger.exception("level callback raised")
            return
        data = np.asarray(chunk, dtype=np.float32)
        if data.ndim == 2 and data.shape[0] == 1:
            data = data[0]
        elif data.ndim == 2 and data.shape[1] == 1:
            data = data[:, 0]

        # Compute level on every chunk and emit to subscribers (UI meter).
        # Also log occasionally for CLI feedback.
        self._chunk_count += 1
        peak = float(np.abs(data).max())
        rms = float(np.sqrt((data ** 2).mean()))
        t_now = time.monotonic() - self._t0
        for cb in self._level_callbacks:
            try:
                cb(rms, peak, t_now)
            except Exception:
                logger.exception("level callback raised")
        if self._chunk_count % 10 == 0:  # ~every 5s at 0.5s blocks
            logger.info("mic level: peak=%.3f rms=%.4f (chunk %d)",
                        peak, rms, self._chunk_count)

        # Archive
        if self._archiver is not None:
            try:
                self._archiver.write(data)
            except Exception:
                logger.exception("archiver write failed")

        # Feed ASR buffer; dispatch a job if the buffer is ripe.
        with self._lock:
            self._asr_buffer = np.concatenate([self._asr_buffer, data])
        self._maybe_dispatch_asr()

    def _maybe_dispatch_asr(self) -> None:
        """If no ASR job is in-flight and we have at least live_chunk_seconds
        buffered, dispatch ALL pending audio as a single job.

        Draining the entire buffer (rather than a fixed N-second slice) keeps
        the pipeline at realtime even if ASR briefly falls behind: the next
        job picks up everything that piled up while the previous job ran.
        """
        sr = self.transcript.sample_rate
        max_chunk = self.settings.live_chunk_seconds * 10  # safety cap (30s)
        with self._lock:
            if self._asr_in_flight:
                return
            buffer_seconds = len(self._asr_buffer) / sr
            if buffer_seconds < self.settings.live_chunk_seconds:
                return
            # Cap the snapshot at max_chunk to keep latency bounded;
            # whatever's left stays in the buffer for the next dispatch.
            n_take = min(len(self._asr_buffer), int(max_chunk * sr))
            snapshot = self._asr_buffer[:n_take]
            snapshot_start = self._buffer_start_time
            self._asr_buffer = self._asr_buffer[n_take:]
            self._buffer_start_time = snapshot_start + len(snapshot) / sr
            self._asr_in_flight = True

        logger.info("dispatching ASR job: %.1fs of audio @ t=%.1fs (buffered=%.1fs)",
                    len(snapshot) / sr, snapshot_start,
                    len(self._asr_buffer) / sr)
        self._asr_executor.submit(self._run_asr_job, snapshot, snapshot_start)

    def _on_annotation(self, annotation, waveform) -> None:
        """Called per diart inference step. Update our cumulative turn list."""
        if annotation is None:
            return
        try:
            new_turns = [
                (float(seg.start), float(seg.end), str(label))
                for seg, _, label in annotation.itertracks(yield_label=True)
            ]
        except Exception:
            logger.exception("failed to read annotation tracks")
            return

        with self._lock:
            self._latest_annotation = annotation
            # Replace the running turn list with diart's cumulative annotation
            # (it's the authoritative re-clustering across the whole session
            # so far; appending would double-count).
            self._all_raw_turns = new_turns
            # Active speakers = those whose latest turn ends near "now".
            t_now = time.monotonic() - self._t0
            active_raw = [spk for ts, te, spk in new_turns if te >= t_now - 1.5]
            # De-dup, normalize to display labels using the same mapping the
            # final transcript will use.
            mapping: dict[str, str] = {}
            for _ts, _te, raw in new_turns:
                if raw not in mapping:
                    mapping[raw] = f"Speaker {len(mapping) + 1}"
            active_display = sorted({mapping.get(s, s) for s in active_raw})

        for cb in self._active_callbacks:
            try:
                cb(active_display, t_now)
            except Exception:
                logger.exception("active callback raised")

    def _run_asr_job(self, audio: np.ndarray, audio_start_time: float) -> None:
        """Worker-thread job: transcribe a chunk, emit words + Segments."""
        try:
            assert self._asr is not None
            sr = self.transcript.sample_rate
            words = self._asr.transcribe(audio, sample_rate=sr)
            # Shift word timestamps from [0, len(audio)) → session-relative.
            for w in words:
                w.start += audio_start_time
                w.end += audio_start_time

            with self._lock:
                self._all_words.extend(words)
                turns = normalize_preserving_names(list(self._all_raw_turns))
                turns = smooth_turns(
                    turns,
                    min_turn_seconds=self.settings.align_min_turn_seconds,
                    merge_gap_seconds=self.settings.align_merge_gap_seconds,
                )
                new_segments = align(
                    words,
                    turns,
                    snap_gap_seconds=self.settings.align_snap_gap_seconds,
                    snap_window_seconds=self.settings.align_snap_window_seconds,
                ) if turns else self._fallback_segments(words)

            # Per-segment emission (the historical scroll cards).
            for seg in new_segments:
                with self._lock:
                    self._next_segment_id += 1
                logger.info("segment: [%.2f-%.2f] %s: %r",
                            seg.start, seg.end, seg.speaker, seg.text[:80])
                for cb in self._segment_callbacks:
                    try:
                        cb(seg)
                    except Exception:
                        logger.exception("segment callback raised")

                # Also emit per-word stream so the UI can animate words in.
                if self._words_callbacks:
                    word_dicts = [
                        {"start": w.start, "end": w.end, "text": w.text}
                        for w in seg.words
                    ]
                    for cb in self._words_callbacks:
                        try:
                            cb(word_dicts, seg.speaker, audio_start_time)
                        except Exception:
                            logger.exception("words callback raised")
        except Exception:
            logger.exception("ASR job failed")
        finally:
            with self._lock:
                self._asr_in_flight = False
        # Immediately re-check the buffer — if more audio piled up while we
        # were transcribing, dispatch the next job right away rather than
        # waiting for the next mic chunk to nudge us.
        self._maybe_dispatch_asr()

    @staticmethod
    def _fallback_segments(words) -> list[Segment]:
        if not words:
            return []
        text = " ".join(w.text.strip() for w in words if w.text.strip())
        return [Segment(
            start=words[0].start,
            end=words[-1].end,
            speaker="Speaker ?",
            text=text,
            words=list(words),
        )]
