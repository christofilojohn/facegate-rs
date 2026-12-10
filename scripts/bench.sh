#!/usr/bin/env bash
# Run every benchmark configuration behind the README's FP32-vs-INT8 table.
# Each configuration runs in its own process so peak RSS is per model.
#
# On macOS this also covers the CoreML-backed providers: gpu, ane and coreml.
set -euo pipefail
cd "$(dirname "$0")/.."

INT8=models/w600k_r50_int8.onnx
[[ -f "$INT8" ]] || { echo "missing $INT8: run tools/quantize.py" >&2; exit 1; }

cargo build --release -p facegate-cli

bench() { # <ep> <threads>
  ./target/release/facegate bench --tag fp32 --ep "$1" --threads "$2"
  ./target/release/facegate bench --tag int8 --embedder "$INT8" --ep "$1" --threads "$2"
}

bench cpu 1
bench cpu 4
if [[ "$(uname -s)" == "Darwin" ]]; then
  bench coreml 1
  bench coreml 4
  bench gpu 1
  ./target/release/facegate bench --tag fp32 --ep ane --threads 1
fi
