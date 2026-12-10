#!/usr/bin/env bash
# Run every benchmark configuration behind the README's FP32-vs-INT8 table.
# Each configuration runs in its own process so peak RSS is per model.
#
#   scripts/bench.sh            # CPU only
#   scripts/bench.sh --coreml   # also CoreML (Apple platforms)
set -euo pipefail
cd "$(dirname "$0")/.."

INT8=models/w600k_r50_int8.onnx
[[ -f "$INT8" ]] || { echo "missing $INT8: run tools/quantize.py" >&2; exit 1; }

features=()
eps=(cpu)
if [[ "${1:-}" == "--coreml" ]]; then
  features=(--features coreml)
  eps+=(coreml)
fi
cargo build --release -p facegate-cli "${features[@]}"

for ep in "${eps[@]}"; do
  for threads in 1 4; do
    ./target/release/facegate bench --tag fp32 --ep "$ep" --threads "$threads"
    ./target/release/facegate bench --tag int8 --embedder "$INT8" --ep "$ep" --threads "$threads"
  done
done
