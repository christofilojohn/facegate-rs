#!/usr/bin/env bash
# Live verification window (macOS, needs ffmpeg). Arguments are passed on:
#
#   scripts/live.sh                 window with the default camera
#   scripts/live.sh --camera 1      another camera (scripts/camera.sh devices)
#   scripts/live.sh --no-gui        print one line per frame instead
#   scripts/live.sh --help          every option
set -euo pipefail
cd "$(dirname "$0")/.."

command -v ffmpeg >/dev/null || { echo "ffmpeg not found: brew install ffmpeg" >&2; exit 1; }
[[ -f models/w600k_r50.onnx && -f models/face_detection_yunet_2023mar.onnx ]] ||
  scripts/fetch.sh models
# rustup installs here without always adding it to PATH.
command -v cargo >/dev/null || PATH="$HOME/.cargo/bin:$PATH"
command -v cargo >/dev/null || { echo "cargo not found: install Rust from https://rustup.rs" >&2; exit 1; }

cargo build --release -p facegate-live
exec target/release/facegate-live "$@"
