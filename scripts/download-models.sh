#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${ROOT_DIR}/models"
mkdir -p "${MODELS_DIR}"

BASE_URL="https://raw.githubusercontent.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB/master/models/onnx"

download_file() {
  local name="$1"
  local dest="${MODELS_DIR}/${name}"
  if [[ -f "${dest}" ]]; then
    echo "Model already exists: ${dest}"
    return 0
  fi
  echo "Downloading ${name}..."
  curl -fL --retry 3 -o "${dest}.tmp" "${BASE_URL}/${name}"
  mv "${dest}.tmp" "${dest}"
  echo "Saved ${dest}"
}

download_file "version-RFB-320.onnx"

if [[ "${1:-}" == "--640" ]]; then
  download_file "version-RFB-640.onnx"
fi
