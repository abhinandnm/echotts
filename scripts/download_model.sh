#!/usr/bin/env bash
set -euo pipefail

MODELS_DIR="$(cd "$(dirname "$0")/.." && pwd)/models"
mkdir -p "$MODELS_DIR"

BASE_REPO="https://huggingface.co/rhasspy/piper-voices/resolve/main"

ALL_VOICES=(
  "en_US-ljspeech-medium"
  "en_US-ljspeech-high"
  "en_US-lessac-high"
  "en_US-ryan-high"
  "en_US-amy-medium"
)

voice_url() {
  local voice="$1"
  case "$voice" in
    en_US-ljspeech-medium) echo "${BASE_REPO}/en/en_US/ljspeech/medium" ;;
    en_US-ljspeech-high)   echo "${BASE_REPO}/en/en_US/ljspeech/high" ;;
    en_US-lessac-high)     echo "${BASE_REPO}/en/en_US/lessac/high" ;;
    en_US-ryan-high)       echo "${BASE_REPO}/en/en_US/ryan/high" ;;
    en_US-amy-medium)      echo "${BASE_REPO}/en/en_US/amy/medium" ;;
    *)
      # Fallback parser for standard <lang_REGION>-<speaker>-<quality> names
      local lang_region="${voice%%-*}"
      local rest="${voice#*-}"
      local speaker="${rest%-*}"
      local quality="${rest##*-}"
      local lang="${lang_region%%_*}"
      echo "${BASE_REPO}/${lang}/${lang_region}/${speaker}/${quality}"
      ;;
  esac
}

download_voice() {
  local voice="$1"
  local url
  url="$(voice_url "$voice")"

  for ext in onnx onnx.json; do
    local dest="${MODELS_DIR}/${voice}.${ext}"
    if [ -s "$dest" ]; then
      echo "Skipping ${voice}.${ext} (already exists)"
      continue
    fi
    echo "Downloading ${voice}.${ext} ..."
    curl -fL "${url}/${voice}.${ext}" -o "$dest"
  done
}

TARGET="${1:-all}"

if [ "$TARGET" = "all" ]; then
  for v in "${ALL_VOICES[@]}"; do
    download_voice "$v"
  done
else
  download_voice "$TARGET"
fi

echo "Done! Saved to ${MODELS_DIR}"
