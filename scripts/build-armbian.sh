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
  local clang_target="$4"
  local gcc_prefix="$5"

  echo "=== Building static musl binary for ${target} (${arch_label}) ==="
  docker run --rm \
    -v "${ROOT_DIR}:/work" \
    -w /work \
    "${image}" \
    bash -lc "
      set -euo pipefail
      SYSROOT=\$(${gcc_prefix}-gcc -print-sysroot)
      export BINDGEN_EXTRA_CLANG_ARGS=\"--target=${clang_target} --sysroot=\${SYSROOT} -I\${SYSROOT}/include -I/usr/local/musl/${gcc_prefix}/include\"
      echo \"Using BINDGEN_EXTRA_CLANG_ARGS=\${BINDGEN_EXTRA_CLANG_ARGS}\"
      cargo build --release --target ${target}
    "

  local out="${DIST_DIR}/face-recognition-client-${arch_label}"
  cp "${ROOT_DIR}/target/${target}/release/face-recognition-client" "${out}"
  ls -lh "${out}"
  if command -v file >/dev/null 2>&1; then
    file "${out}"
  fi
}

case "${TARGET_ARG}" in
  aarch64|arm64)
    build_target "aarch64-unknown-linux-musl" "arm64" "messense/rust-musl-cross:aarch64-musl" "aarch64-unknown-linux-musl" "aarch64-linux-musl"
    ;;
  armv7|armhf)
    build_target "armv7-unknown-linux-musleabihf" "armv7" "messense/rust-musl-cross:armv7-musleabihf" "armv7-unknown-linux-musleabihf" "arm-linux-musleabihf"
    ;;
  all)
    build_target "aarch64-unknown-linux-musl" "arm64" "messense/rust-musl-cross:aarch64-musl" "aarch64-unknown-linux-musl" "aarch64-linux-musl"
    build_target "armv7-unknown-linux-musleabihf" "armv7" "messense/rust-musl-cross:armv7-musleabihf" "armv7-unknown-linux-musleabihf" "arm-linux-musleabihf"
    ;;
  *)
    echo "Usage: $0 [aarch64|armv7|all]" >&2
    exit 1
    ;;
esac
