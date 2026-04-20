#!/usr/bin/env bash
# Generate a small two-speaker test fixture using macOS `say`.
# Output: tests/fixtures/two_speakers.wav (16 kHz mono, ~12s).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="$ROOT/tests/fixtures"
OUT="$OUT_DIR/two_speakers.wav"
mkdir -p "$OUT_DIR"

if [ -f "$OUT" ]; then
  echo "fixture exists: $OUT"
  exit 0
fi

TMP=$(mktemp -d)
trap "rm -rf $TMP" EXIT

# Speaker A — Samantha (US, female). `say` writes AIFF/CAFF; we use --data-format
# to get a wav we can splice.
say -v Samantha -o "$TMP/a1.aiff" \
  "Hello there. I am the first speaker in this short test recording."
say -v Daniel -o "$TMP/b1.aiff" \
  "Greetings. I am the second speaker, and my voice is rather different."
say -v Samantha -o "$TMP/a2.aiff" \
  "Yes, quite different. We will see if the diarizer picks this up."
say -v Daniel -o "$TMP/b2.aiff" \
  "Indeed. Two speakers, alternating, with clean audio."

# Concatenate via ffmpeg's concat demuxer (re-decodes properly).
CAT="$TMP/list.txt"
for f in a1 b1 a2 b2; do
  echo "file '$TMP/$f.aiff'" >> "$CAT"
done
ffmpeg -y -nostdin -loglevel error -f concat -safe 0 -i "$CAT" \
  -ar 16000 -ac 1 -sample_fmt s16 "$OUT"

DUR=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$OUT")
echo "wrote: $OUT ($(du -h "$OUT" | cut -f1), ${DUR}s)"
