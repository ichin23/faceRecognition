#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="${ROOT_DIR}/dist"
mkdir -p "${DIST_DIR}"

TARGET_ARG="${1:-all}"

build_target() {
  local target="$1"
  local arch_label="$2"
  local image="$3"

  echo "=== Building static musl binary for ${target} (${arch_label}) ==="
  docker run --rm \
    -v "${ROOT_DIR}:/work" \
    -w /work \
    "${image}" \
    cargo build --release --target "${target}"

  cp "${ROOT_DIR}/target/${target}/release/face-recognition-client" \
     "${DIST_DIR}/face-recognition-client-${arch_label}"
  ls -lh "${DIST_DIR}/face-recognition-client-${arch_label}"
}

case "${TARGET_ARG}" in
  aarch64|arm64)
    build_target "aarch64-unknown-linux-musl" "arm64" "messense/rust-musl-cross:aarch64-musl"
    ;;
  armv7|armhf)
    build_target "armv7-unknown-linux-musleabihf" "armv7" "messense/rust-musl-cross:armv7-musleabihf"
    ;;
  all)
    build_target "aarch64-unknown-linux-musl" "arm64" "messense/rust-musl-cross:aarch64-musl"
    build_target "armv7-unknown-linux-musleabihf" "armv7" "messense/rust-musl-cross:armv7-musleabihf"
    ;;
  *)
    echo "Usage: $0 [aarch64|armv7|all]" >&2
    exit 1
    ;;
esac
