"""Wav2vec2 forced alignment: refine word timestamps to ±20 ms.

Whisper.cpp produces text + cross-attention-derived word timestamps with
±100-200 ms error. Forced alignment runs CTC Viterbi over a wav2vec2
character-level emission matrix to find the most-likely audio
segmentation given the (already-known) transcript text. Each word's
start/end is then snapped to where the audio actually contains it.

This is the WhisperX approach for English.

Usage:
    aligner = ForcedAligner(model_dir)
    aligner.load()
    refined = aligner.align(audio, sample_rate=16000, words=words)

The function returns a *new* list of Word objects with corrected
timestamps. Words that can't be aligned (non-verbal markers like
``[BLANK_AUDIO]``, OOV words) are passed through unchanged so the
transcript stays complete.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..output.transcript import Word

logger = logging.getLogger(__name__)


# A word is "non-verbal" if its text is wrapped in [brackets] or
# (parens) — whisper.cpp uses these for markers like "[BLANK_AUDIO]",
# "[MUSIC]", "(applause)" etc. We can't align those.
_NONVERBAL_RE = re.compile(r"^\s*[\[(].*[\])]\s*$")
# Strip everything that isn't a wav2vec2 vocab character. The
# librispeech vocab is uppercase A-Z plus space and apostrophe.
_KEEP_CHARS = re.compile(r"[^A-Z' ]")


def _is_nonverbal(text: str) -> bool:
    return bool(_NONVERBAL_RE.match(text or ""))


def _clean_word(text: str) -> str:
    """Reduce a word to wav2vec2-vocab characters. Returns '' if nothing
    survives (e.g. emoji-only)."""
    s = (text or "").upper()
    s = _KEEP_CHARS.sub("", s)
    return s.strip()


# ---------------------------------------------------------------------------
# CTC trellis + backtrack (canonical algorithm; see PyTorch's
# forced-alignment tutorial). Implemented in pure numpy so it doesn't
# need torch on the call path.
# ---------------------------------------------------------------------------

def _build_trellis(emission: np.ndarray, tokens: list[int],
                   blank_id: int = 0) -> np.ndarray:
    """Build a trellis matrix for CTC forced alignment.

    emission: log-prob matrix [T, V]
    tokens:   target token IDs (no leading blank inserted)
    Returns:  trellis [T+1, L+1] of cumulative log-probs.
    """
    num_frames = emission.shape[0]
    num_tokens = len(tokens)
    # Use float64 for numerical stability over long audio.
    trellis = np.full((num_frames + 1, num_tokens + 1), -np.inf, dtype=np.float64)
    trellis[0, 0] = 0.0
    for t in range(num_frames):
        # stay-in-place: emit blank (or repeat the same token).
        trellis[t + 1, 0] = trellis[t, 0] + emission[t, blank_id]
        # advance: emit next token.
        if num_tokens > 0:
            stay = trellis[t, 1:] + emission[t, blank_id]
            advance = trellis[t, :-1] + emission[t, tokens]
            trellis[t + 1, 1:] = np.maximum(stay, advance)
    return trellis


@dataclass(slots=True, frozen=True)
class _Segment:
    token_idx: int   # index into the tokens array
    start: int       # start frame (inclusive)
    end: int         # end frame (exclusive)
    score: float


def _backtrack(trellis: np.ndarray, emission: np.ndarray,
               tokens: list[int], blank_id: int = 0) -> list[_Segment] | None:
    """Trace the most-likely alignment path through the trellis.

    Returns one _Segment per token. Returns None if the trellis ends in
    -inf (no feasible alignment).
    """
    if not tokens:
        return []
    t = trellis.shape[0] - 1
    j = trellis.shape[1] - 1
    if not np.isfinite(trellis[t, j]):
        return None

    path: list[_Segment] = []
    while j > 0:
        # We're at trellis[t, j]; came from either trellis[t-1, j]
        # (stayed in token j-1, i.e. emitted blank or repeat) or
        # trellis[t-1, j-1] (advanced to token j).
        if t == 0:
            return None
        stayed   = trellis[t - 1, j]     + emission[t - 1, blank_id]
        advanced = trellis[t - 1, j - 1] + emission[t - 1, tokens[j - 1]]
        if advanced >= stayed:
            # Advance: we just entered token j-1 at frame t-1.
            path.append(_Segment(
                token_idx=j - 1,
                start=t - 1,
                end=t,
                score=float(emission[t - 1, tokens[j - 1]]),
            ))
            j -= 1
        # Either way, step back one frame.
        t -= 1
    path.reverse()
    # Extend each segment's `end` to include all the trailing blank/repeat
    # frames (they belong to the same token).
    extended: list[_Segment] = []
    for i, seg in enumerate(path):
        end = path[i + 1].start if i + 1 < len(path) else trellis.shape[0] - 1
        extended.append(_Segment(seg.token_idx, seg.start, end, seg.score))
    return extended


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class ForcedAligner:
    def __init__(self, model_dir: Path, device: str | None = None):
        self.model_dir = Path(model_dir)
        # Auto-pick device: prefer MPS on Apple Silicon, else CPU.
        if device is None:
            try:
                import torch
                if torch.backends.mps.is_available():
                    device = "mps"
                else:
                    device = "cpu"
            except Exception:
                device = "cpu"
        self.device = device
        self._model = None
        self._processor = None
        self._blank_id: int | None = None
        self._char_to_id: dict[str, int] = {}

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        import torch

        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"forced-align model not found at {self.model_dir} — "
                "run scripts/download_models.sh"
            )
        logger.info("loading wav2vec2 forced-aligner from %s on %s",
                    self.model_dir.name, self.device)
        self._processor = Wav2Vec2Processor.from_pretrained(str(self.model_dir))
        model = Wav2Vec2ForCTC.from_pretrained(str(self.model_dir))
        try:
            model = model.to(self.device)
        except Exception:
            logger.warning("falling back to CPU (couldn't move model to %s)",
                           self.device)
            self.device = "cpu"
            model = model.to("cpu")
        model.eval()
        self._model = model
        # Cache vocab for tokenization.
        vocab = self._processor.tokenizer.get_vocab()
        self._char_to_id = vocab
        # The blank symbol is conventionally "<pad>" in wav2vec2-base.
        self._blank_id = vocab.get("<pad>", 0)
        # Stash torch reference so callers don't have to import.
        self._torch = torch

    @property
    def downsample_ratio(self) -> int:
        # wav2vec2-base striding: 320 samples per emission frame.
        return 320

    def _text_to_token_ids(self, text: str) -> list[int]:
        """Tokenize a (cleaned) string to vocab IDs. Skip characters that
        aren't in the vocab — that's the OOV fallback path."""
        ids: list[int] = []
        # wav2vec2 vocab uses "|" as the word separator.
        sep = self._char_to_id.get("|")
        first = True
        for word in text.split(" "):
            if not word:
                continue
            if not first and sep is not None:
                ids.append(sep)
            for ch in word:
                cid = self._char_to_id.get(ch)
                if cid is not None:
                    ids.append(cid)
            first = False
        return ids

    def align(self, audio: np.ndarray, sample_rate: int,
              words: list[Word]) -> list[Word]:
        """Return a new Word list with refined timestamps."""
        if not words:
            return []
        if sample_rate != 16_000:
            raise ValueError(
                f"forced aligner needs 16 kHz audio, got {sample_rate}"
            )

        # Identify which words to align (verbal & with non-empty cleaned text).
        verbal_idx: list[int] = []
        cleaned: list[str] = []
        for i, w in enumerate(words):
            if _is_nonverbal(w.text):
                continue
            c = _clean_word(w.text)
            if not c:
                continue
            verbal_idx.append(i)
            cleaned.append(c)
        if not verbal_idx:
            return list(words)

        try:
            self.load()
        except Exception:
            logger.exception("forced aligner failed to load; passing through")
            return list(words)

        # Build the full token sequence and remember word boundaries
        # (token index ranges) so we can group tokens back to words.
        full = " ".join(cleaned)
        token_ids = self._text_to_token_ids(full)
        if not token_ids:
            return list(words)

        # Word ranges into token_ids.
        sep_id = self._char_to_id.get("|")
        word_token_ranges: list[tuple[int, int]] = []
        i = 0
        for w in cleaned:
            n = len(w)
            word_token_ranges.append((i, i + n))
            i += n
            if sep_id is not None:
                i += 1  # skip the word separator
        assert i - (1 if sep_id is not None and cleaned else 0) <= len(token_ids)

        # Run the model.
        try:
            torch = self._torch
            inputs = self._processor(
                audio.astype(np.float32, copy=False),
                sampling_rate=16_000,
                return_tensors="pt",
            )
            input_values = inputs.input_values.to(self.device)
            with torch.inference_mode():
                logits = self._model(input_values).logits
            emission = torch.log_softmax(logits, dim=-1)[0].cpu().numpy().astype(np.float64)
        except Exception:
            logger.exception("wav2vec2 forward pass failed; passing through")
            return list(words)

        # Trellis + backtrack.
        try:
            trellis = _build_trellis(emission, token_ids,
                                      blank_id=self._blank_id or 0)
            path = _backtrack(trellis, emission, token_ids,
                              blank_id=self._blank_id or 0)
        except Exception:
            logger.exception("trellis/backtrack failed; passing through")
            return list(words)
        if path is None or len(path) != len(token_ids):
            logger.warning(
                "forced alignment infeasible (path=%s, tokens=%d); passing through",
                "None" if path is None else len(path), len(token_ids),
            )
            return list(words)

        # Group token segments → word time ranges.
        ratio = self.downsample_ratio / 16_000.0  # seconds per frame
        word_times: list[tuple[float, float, float]] = []  # (start, end, mean_score)
        for (lo, hi) in word_token_ranges:
            if lo >= hi or hi > len(path):
                word_times.append((float("nan"), float("nan"), float("nan")))
                continue
            segs = path[lo:hi]
            start = segs[0].start * ratio
            end = segs[-1].end * ratio
            scores = [s.score for s in segs]
            mean = float(np.mean(scores)) if scores else float("nan")
            word_times.append((start, end, mean))

        # Build refined Word list, preserving non-verbal entries and OOV.
        out: list[Word] = []
        v_iter = iter(zip(verbal_idx, word_times))
        next_v = next(v_iter, None)
        for i, w in enumerate(words):
            if next_v is not None and next_v[0] == i:
                _, (s, e, _score) = next_v
                if np.isfinite(s) and np.isfinite(e) and e > s:
                    out.append(Word(start=float(s), end=float(e),
                                     text=w.text, confidence=w.confidence))
                else:
                    out.append(w)
                next_v = next(v_iter, None)
            else:
                out.append(w)
        return out
