#!/usr/bin/env bash
set -euo pipefail

MODELS_DIR="$(cd "$(dirname "$0")/.." && pwd)/models"
mkdir -p "$MODELS_DIR"

# Optional first arg: "int8" for smaller/lighter RAM usage, or "fp32" (default)
VARIANT="${1:-fp32}"
RELEASE_URL="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1"

if [ "$VARIANT" = "int8" ]; then
  MODEL_FILE="kokoro-v1.0.int8.onnx"
else
  MODEL_FILE="kokoro-v1.0.onnx"
fi

VOICES_FILE="voices-v1.0.bin"

if [ ! -s "${MODELS_DIR}/${MODEL_FILE}" ]; then
  echo "Downloading ${MODEL_FILE} ..."
  curl -fL "${RELEASE_URL}/${MODEL_FILE}" -o "${MODELS_DIR}/${MODEL_FILE}"
else
  echo "Skipping ${MODEL_FILE} (already exists)"
fi

if [ ! -s "${MODELS_DIR}/${VOICES_FILE}" ]; then
  echo "Downloading ${VOICES_FILE} ..."
  curl -fL "${RELEASE_URL}/${VOICES_FILE}" -o "${MODELS_DIR}/${VOICES_FILE}"
else
  echo "Skipping ${VOICES_FILE} (already exists)"
fi

echo "Done! Kokoro model files saved to ${MODELS_DIR}"
