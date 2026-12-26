#!/usr/bin/env bash
set -euo pipefail

MODELS_DIR="$(cd "$(dirname "$0")/.." && pwd)/models"
mkdir -p "$MODELS_DIR"

VOICE="${1:-en_US-ljspeech-medium}"
BASE_URL="https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/ljspeech/medium"

if [ "$VOICE" = "en_US-ljspeech-high" ]; then
  BASE_URL="https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/ljspeech/high"
fi

echo "Downloading ${VOICE}.onnx ..."
curl -fL "${BASE_URL}/${VOICE}.onnx" -o "${MODELS_DIR}/${VOICE}.onnx"
echo "Downloading ${VOICE}.onnx.json ..."
curl -fL "${BASE_URL}/${VOICE}.onnx.json" -o "${MODELS_DIR}/${VOICE}.onnx.json"
echo "Done! Saved to ${MODELS_DIR}"
