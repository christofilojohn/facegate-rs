#!/usr/bin/env bash
# Try the verifier with a webcam (macOS, needs ffmpeg).
#
#   scripts/camera.sh enroll [image]   save a reference photo
#   scripts/camera.sh verify [image]   take a probe photo and compare it to the reference
#   scripts/camera.sh devices          list cameras
#
# Passing an image path uses that file instead of the camera.
# CAMERA=<index> picks a camera (default 0). Photos go to data/camera/, which
# is git-ignored.
set -euo pipefail
cd "$(dirname "$0")/.."

DIR=data/camera
REF=$DIR/reference.jpg
PROBE=$DIR/probe.jpg
CAMERA=${CAMERA:-0}
BIN=target/release/facegate

capture() { # <out>
  command -v ffmpeg >/dev/null || { echo "ffmpeg not found: brew install ffmpeg" >&2; exit 1; }
  echo "Look at the camera..." >&2
  sleep 1
  # Skip the first frames so auto-exposure can settle.
  ffmpeg -hide_banner -loglevel error -y -f avfoundation -pixel_format uyvy422 -framerate 30 \
    -i "${CAMERA}:none" -vf "select=gte(n\,20)" -frames:v 1 -q:v 2 "$1" || {
    echo "capture failed: allow camera access for your terminal in" >&2
    echo "System Settings > Privacy & Security > Camera, or try CAMERA=1" >&2
    exit 1
  }
  echo "saved $1" >&2
}

take() { # <out> [image]
  mkdir -p "$DIR"
  if [[ -n "${2:-}" ]]; then cp "$2" "$1"; else capture "$1"; fi
}

case "${1:-}" in
  devices)
    ffmpeg -hide_banner -f avfoundation -list_devices true -i "" 2>&1 | grep -v "^Error" || true
    ;;
  enroll)
    take "$REF" "${2:-}"
    ;;
  verify)
    [[ -f "$REF" ]] || { echo "no reference yet: run scripts/camera.sh enroll" >&2; exit 1; }
    take "$PROBE" "${2:-}"
    [[ -f models/w600k_r50.onnx && -f models/face_detection_yunet_2023mar.onnx ]] ||
      scripts/fetch.sh models
    if [[ ! -x "$BIN" ]]; then
      # rustup installs here without always adding it to PATH.
      command -v cargo >/dev/null || PATH="$HOME/.cargo/bin:$PATH"
      command -v cargo >/dev/null || { echo "cargo not found: install Rust from https://rustup.rs" >&2; exit 1; }
      cargo build --release -p facegate-cli
    fi
    "$BIN" verify "$REF" "$PROBE"
    ;;
  *)
    sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
