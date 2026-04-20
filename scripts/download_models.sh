#!/usr/bin/env bash
# Download all models for the Listener project.
# Logs to /tmp/listener_download.log; safe to re-run (skips existing files).
set -uo pipefail

ROOT="/Users/nick/ActiveProjects/Listener/models"
WCPP="$ROOT/whisper-cpp"
MOON="$ROOT/moonshine"
PYAN="$ROOT/pyannote"

log() { echo "[$(date +%H:%M:%S)] $*"; }

dl() {
  # dl <url> <out_path>
  local url="$1" out="$2"
  if [ -s "$out" ]; then
    log "SKIP (exists): $out"
    return 0
  fi
  log "GET $url"
  curl -fL --retry 3 --retry-delay 2 -o "$out.part" "$url" \
    && mv "$out.part" "$out" \
    && log "OK   $out ($(du -h "$out" | cut -f1))" \
    || { log "FAIL $url"; rm -f "$out.part"; return 1; }
}

dl_hf_gated() {
  # dl_hf_gated <repo> <file> <out_path>
  local repo="$1" file="$2" out="$3"
  if [ -s "$out" ]; then
    log "SKIP (exists): $out"
    return 0
  fi
  local token=""
  [ -f "$HOME/.cache/huggingface/token" ] && token=$(cat "$HOME/.cache/huggingface/token")
  local url="https://huggingface.co/$repo/resolve/main/$file"
  log "GET (gated) $url"
  curl -fL --retry 3 --retry-delay 2 \
       -H "Authorization: Bearer $token" \
       -o "$out.part" "$url" \
    && mv "$out.part" "$out" \
    && log "OK   $out ($(du -h "$out" | cut -f1))" \
    || { log "FAIL $url"; rm -f "$out.part"; return 1; }
}

log "=== Listener model download start ==="

# --- Whisper.cpp ggml models (Metal accelerated on M4 Max) ---
# Source: https://huggingface.co/ggerganov/whisper.cpp
WBASE="https://huggingface.co/ggerganov/whisper.cpp/resolve/main"
dl "$WBASE/ggml-small.bin"     "$WCPP/ggml-small.bin"
dl "$WBASE/ggml-medium.bin"    "$WCPP/ggml-medium.bin"
dl "$WBASE/ggml-large-v3.bin"  "$WCPP/ggml-large-v3.bin"

# --- Moonshine ONNX models (Useful Sensors) ---
# Source: https://huggingface.co/UsefulSensors/moonshine
# Each model has 4 ONNX files: preprocess, encode, uncached_decode, cached_decode + tokenizer
for size in tiny base; do
  mkdir -p "$MOON/$size"
  MBASE="https://huggingface.co/UsefulSensors/moonshine/resolve/main/onnx/$size"
  for f in preprocess.onnx encode.onnx uncached_decode.onnx cached_decode.onnx; do
    dl "$MBASE/$f" "$MOON/$size/$f"
  done
done
# Tokenizer + configs only exist under onnx/merged/base/float/ in this repo.
# Moonshine tiny and base share the same tokenizer, so we fetch once and copy.
TOKBASE="https://huggingface.co/UsefulSensors/moonshine/resolve/main/onnx/merged/base/float"
for f in tokenizer.json tokenizer_config.json special_tokens_map.json; do
  dl "$TOKBASE/$f" "$MOON/base/$f"
  # Mirror to tiny/ since the same tokenizer applies.
  if [ -s "$MOON/base/$f" ] && [ ! -s "$MOON/tiny/$f" ]; then
    cp "$MOON/base/$f" "$MOON/tiny/$f"
    log "COPY $MOON/base/$f -> $MOON/tiny/$f"
  fi
done

# --- pyannote diarization (gated; needs HF token + accepted license) ---
# Segmentation 3.0
dl_hf_gated "pyannote/segmentation-3.0" "pytorch_model.bin" \
            "$PYAN/segmentation-3.0.bin"
dl_hf_gated "pyannote/segmentation-3.0" "config.yaml" \
            "$PYAN/segmentation-3.0.config.yaml"

# Speaker diarization 3.1 pipeline config (pulls embedding + segmentation refs)
dl_hf_gated "pyannote/speaker-diarization-3.1" "config.yaml" \
            "$PYAN/speaker-diarization-3.1.config.yaml"

# WeSpeaker ECAPA-TDNN embedding model used by diarization-3.1
dl_hf_gated "pyannote/wespeaker-voxceleb-resnet34-LM" "pytorch_model.bin" \
            "$PYAN/wespeaker-voxceleb-resnet34-LM.bin"
dl_hf_gated "pyannote/wespeaker-voxceleb-resnet34-LM" "config.yaml" \
            "$PYAN/wespeaker-voxceleb-resnet34-LM.config.yaml"

log "=== Listener model download complete ==="
log "Final sizes:"
du -sh "$WCPP" "$MOON" "$PYAN" 2>&1 | tee -a /dev/stderr
