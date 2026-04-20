# M4b — Forced alignment via wav2vec2 (sub-word timing precision)

**Goal**: replace whisper.cpp's cross-attention–based word timestamps
(±100–200ms error) with forced alignment from a CTC-trained wav2vec2
model (±10–20ms error). This is the WhisperX approach.

**Effort**: ~3 hours.
**Adds**: one new model file (~360 MB).

Read `docs/plans/M4-diarization-quality.md` first for context.
**Recommended**: do M4a *before* this — it's cheap and the silence-snapping
heuristics compound nicely with better word timestamps.

## What forced alignment is

Whisper produces text + rough word timestamps. Forced alignment takes that
text and the original audio and computes, for each word, the *exact* audio
range where it was spoken. It does this with a separate model trained for
character-level CTC: wav2vec2 outputs per-frame character probabilities;
the forced-aligner runs Viterbi over those probabilities to find the most
likely time-segmentation given the known transcript.

Result: each word's `start` and `end` are pinned to where the audio
actually contains that word, ±20ms instead of ±200ms.

## Architecture: where it goes

This is a **post-Whisper second pass over the same audio**. Both the live
and batch pipelines benefit. Add it as a new module:

```
src/listener/asr/
  whisper_cpp.py        # existing — gets transcripts + rough timestamps
  forced_align.py       # NEW — refines word timestamps
```

The new module exposes:

```python
class ForcedAligner:
    def __init__(self, model_path: Path, device: str = "cpu"):
        ...
    def load(self) -> None: ...
    def align(
        self,
        audio: np.ndarray,
        sample_rate: int,
        words: list[Word],
    ) -> list[Word]:
        """Return new Word objects with refined start/end times.

        Words whose text can't be aligned (e.g. [BLANK_AUDIO] markers,
        non-verbal annotations like [MUSIC]) are returned unchanged.
        """
```

## Model choice

Use **`facebook/wav2vec2-base-960h`** (~360 MB ONNX or ~360 MB safetensors).

Reasoning:
- English-only, Librispeech-trained → matches our use case.
- "Base" not "large" — alignment doesn't need huge capacity, and base runs
  ~5× faster on CPU. Large gains <2% accuracy on alignment.
- Same model WhisperX uses by default for English.

Alternative if multilingual is ever needed: `voidful/wav2vec2-xlsr-multilingual-56`
(~1.2 GB) — worth noting but English-only is fine for now.

### How to download

Add to `scripts/download_models.sh`:

```bash
# wav2vec2 for forced alignment (M4b)
mkdir -p models/wav2vec2
if [ ! -f models/wav2vec2/wav2vec2-base-960h/pytorch_model.bin ]; then
  python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='facebook/wav2vec2-base-960h',
    local_dir='models/wav2vec2/wav2vec2-base-960h',
    local_dir_use_symlinks=False,
)
"
fi
```

### Dependency

`pyproject.toml` already pulls torch + torchaudio. Add `transformers` if
not already in (it's likely a transitive dep of pyannote):

```toml
"transformers>=4.40,<5.0",
```

## Implementation

### Algorithm (in `forced_align.py`)

```python
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
import numpy as np
from ..output.transcript import Word

class ForcedAligner:
    def __init__(self, model_dir: Path, device: str = "cpu"):
        self.model_dir = Path(model_dir)
        self.device = device
        self._model = None
        self._processor = None

    def load(self) -> None:
        if self._model is not None:
            return
        self._processor = Wav2Vec2Processor.from_pretrained(str(self.model_dir))
        self._model = Wav2Vec2ForCTC.from_pretrained(str(self.model_dir)).to(self.device)
        self._model.eval()

    @torch.no_grad()
    def align(self, audio, sample_rate, words):
        if not words:
            return words
        if sample_rate != 16_000:
            raise ValueError(f"forced aligner needs 16kHz audio, got {sample_rate}")
        self.load()

        # 1. Run wav2vec2 → emission matrix [T, C]
        inputs = self._processor(audio, sampling_rate=16_000, return_tensors="pt")
        logits = self._model(inputs.input_values.to(self.device)).logits.cpu()
        emissions = torch.log_softmax(logits, dim=-1).squeeze(0)  # [T, C]

        # 2. Build the target token sequence from the word texts.
        # Filter out non-verbal markers — anything in brackets like
        # [BLANK_AUDIO], [MUSIC], (laughs), etc.
        verbal_idx, transcript_chars = [], []
        for i, w in enumerate(words):
            t = _clean_text(w.text)
            if t and not _is_nonverbal(w.text):
                verbal_idx.append(i)
                transcript_chars.append(t)
        if not verbal_idx:
            return words
        full_transcript = " ".join(transcript_chars).upper()
        token_ids = self._processor.tokenizer(full_transcript)["input_ids"]

        # 3. Forced alignment: trellis + backtrack.
        trellis = _build_trellis(emissions, token_ids, self._blank_id())
        path = _backtrack(trellis, emissions, token_ids, self._blank_id())
        if path is None:
            return words  # alignment failed — degrade gracefully

        # 4. Convert path frames → audio time, group by word.
        # wav2vec2-base downsamples by ~320× → ~20ms per frame at 16kHz.
        frame_to_time = lambda f: f * 320 / 16_000.0
        # ... walk path, accumulating start/end of each token, then group
        # tokens back into words using the word boundaries (spaces) in
        # `full_transcript`.
        word_times = _path_to_word_times(path, full_transcript, frame_to_time)

        # 5. Build refined Word list, preserving non-verbal entries.
        out = []
        v_iter = iter(zip(verbal_idx, word_times))
        next_v = next(v_iter, None)
        for i, w in enumerate(words):
            if next_v is not None and next_v[0] == i:
                _, (s, e) = next_v
                out.append(Word(start=s, end=e, text=w.text,
                                confidence=w.confidence))
                next_v = next(v_iter, None)
            else:
                out.append(w)  # unchanged
        return out
```

The trellis + backtrack helpers are standard CTC forced alignment — see
`https://pytorch.org/audio/stable/tutorials/forced_alignment_tutorial.html`
for the canonical implementation. Adapt directly; ~80 lines.

### Where to call it

**Batch pipeline** (`pipeline/batch.py`), insert after `asr.transcribe`:

```python
words = asr.transcribe(audio, sample_rate=settings.sample_rate)
console.print(f"  {len(words)} words")

console.print("[dim]Refining word timestamps (forced alignment)...[/dim]")
aligner = ForcedAligner(settings.wav2vec2_model)
words = aligner.align(audio, settings.sample_rate, words)
```

**Live pipeline** (`pipeline/live.py`), inside `_post_diarize()` or as a
new `_post_align()` step right before the final `align(words, turns)` call:

```python
def _post_align(self) -> None:
    from ..asr.forced_align import ForcedAligner
    from ..audio import FileSource
    wav = self.session_dir / "audio.wav"
    if not wav.exists() or not self._all_words:
        return
    audio = FileSource(wav, sample_rate=self.transcript.sample_rate).load_full()
    aligner = ForcedAligner(self.settings.wav2vec2_model)
    aligner.load()
    refined = aligner.align(audio, self.transcript.sample_rate,
                            list(self._all_words))
    with self._lock:
        self._all_words = refined
```

Call `_post_align()` from `stop()` BEFORE `_post_diarize()` (so refined
word times are used in the final align against turns).

**Live ticker / per-job alignment**: do *not* use forced alignment in the
live path. It's a second model invocation per chunk and would re-introduce
the lag we just fixed in M3. Forced alignment is a finalize-only step.

### Settings additions

In `config.py`:

```python
wav2vec2_model: Path = MODELS_DIR / "wav2vec2" / "wav2vec2-base-960h"
forced_align_enabled: bool = True   # so it can be turned off if it breaks
```

### CLI

Add a flag to `transcribe`:

```python
no_forced_align: bool = typer.Option(
    False, "--no-forced-align",
    help="Skip wav2vec2 forced alignment (faster but coarser word timestamps).",
),
```

So users can opt out for speed.

## Tests

Add `tests/test_forced_align.py`:

1. `test_aligner_passes_through_when_no_words` — empty input → empty output.
2. `test_aligner_preserves_nonverbal` — `[Word(..., text="[BLANK_AUDIO]")]`
   → returned unchanged.
3. `test_aligner_refines_known_word_times` — synthesize a short clip with
   `say` (e.g. "hello world", record at 16kHz), give the aligner words
   with deliberately-wrong timestamps (start=0, end=duration for both),
   verify the returned timestamps are within ±50ms of true onsets.
   Mark `@pytest.mark.slow` because it loads a 360MB model.

For the slow test, generate a tiny fixture in `scripts/make_align_fixture.sh`:

```bash
say -v Samantha -o tests/fixtures/hello_world.aiff "hello world"
ffmpeg -y -i tests/fixtures/hello_world.aiff -ar 16000 -ac 1 \
       tests/fixtures/hello_world.wav
rm tests/fixtures/hello_world.aiff
```

## Validation

Same protocol as M4a:
1. Re-process `sessions/2026-04-19_164752/audio.wav` via
   `listener transcribe`. Compare to the M3-saved transcript.
2. Listen to a few boundaries in Audacity. Words at speaker handoffs
   should now have visibly tight start/end times that match audio onsets.
3. Run the synthetic two-speaker fixture; speaker-flip count should be
   exactly N (the ground truth).

## Performance

Forced alignment cost on M4 Max for typical 10-min session:
- Model load: ~1.5s (one time per process)
- wav2vec2 forward pass on 10min @ 16kHz: ~3-5s on MPS, ~15-20s on CPU
- Trellis + backtrack: <1s

Total: adds ~5-20s to finalize on top of pyannote's ~50s. Acceptable.

If MPS works for the wav2vec2 forward pass (it should — `transformers`
supports it via `.to("mps")`), use it. Add `device` resolution similar to
how pyannote handles it.

## Risks & gotchas

- **Tokenizer mismatch.** wav2vec2-base-960h uses Librispeech's character
  vocab (uppercase, no punctuation). The Whisper transcript will have
  punctuation and mixed case. The `_clean_text` helper must strip
  punctuation and uppercase everything before tokenization.
- **Out-of-vocab words**: if Whisper transcribes a brand name or rare
  word that the wav2vec2 tokenizer can't represent, the trellis won't
  find a path. Fall back to the original timestamps for that word.
- **Long audio**: wav2vec2 forward pass holds the full audio in memory.
  For >30min sessions, chunk the audio (e.g. 5-min windows with 5s
  overlap) and align each chunk separately. Not needed for v1 but worth
  noting if someone records a 2hr meeting.
- **Numerical stability of the trellis**: the canonical PyTorch tutorial
  uses log-prob accumulation in float32. If you see NaN paths, check that
  emissions are log-softmaxed (not raw logits).

## Out of scope for M4b

- Speaker profiles / cross-session identity → M4c.
- VAD upstream → M5.
- Anything that touches the live path beyond the post-stop finalize step.

## Definition of done

- [ ] `wav2vec2-base-960h` downloaded into `./models/`; `download_models.sh`
      updated.
- [ ] `src/listener/asr/forced_align.py` implemented; tests pass.
- [ ] Wired into `pipeline/batch.py` and `pipeline/live.py:stop()`.
- [ ] `--no-forced-align` flag on `listener transcribe`.
- [ ] Validation: re-process at least one real saved session; compare
      boundary precision to the M3 baseline by ear with Audacity. Should
      be visibly tighter.
