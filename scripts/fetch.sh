#!/usr/bin/env bash
# Download models and the LFW evaluation data. Nothing fetched here is committed.
# `scripts/fetch.sh models` fetches only the two models (about 280 MB download).
#
#   models/face_detection_yunet_2023mar.onnx   YuNet detector (opencv_zoo, MIT)
#   models/w600k_r50.onnx                      ArcFace R50 (InsightFace buffalo_l,
#                                              NON-COMMERCIAL RESEARCH USE ONLY)
#   data/lfw/                                  LFW images (original, un-funneled)
#   data/pairs.txt                             official 6,000-pair protocol
#
# Every file is verified against a pinned SHA-256. The LFW checksums are the
# ones scikit-learn pins in sklearn/datasets/_lfw.py; the model checksums were
# pinned from the upstream release files.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p models data

sha256() { shasum -a 256 "$1" | awk '{print $1}'; }

# fetch <dest> <sha256> <url> [fallback-url...]
fetch() {
  local dest="$1" want="$2"
  shift 2
  if [[ -f "$dest" && "$(sha256 "$dest")" == "$want" ]]; then
    echo "ok       $dest"
    return 0
  fi
  local url
  for url in "$@"; do
    echo "fetch    $dest <- $url"
    if curl -fL --retry 3 --connect-timeout 20 -o "$dest.part" "$url"; then
      local got
      got="$(sha256 "$dest.part")"
      if [[ "$got" == "$want" ]]; then
        mv "$dest.part" "$dest"
        echo "verified $dest"
        return 0
      fi
      echo "checksum mismatch for $dest from $url: got $got, want $want" >&2
    fi
    rm -f "$dest.part"
  done
  echo "FAILED   $dest" >&2
  return 1
}

YUNET_SHA=8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
BUFFALO_SHA=80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f
W600K_SHA=4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43
LFW_SHA=055f7d9c632d7370e6fb4afc7468d40f970c34a80d4c6f50ffec63f5a8d536c0
PAIRS_SHA=ea42330c62c92989f9d7c03237ed5d591365e89b3e649747777b70e692dc1592

fetch models/face_detection_yunet_2023mar.onnx "$YUNET_SHA" \
  "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"

if [[ -f models/w600k_r50.onnx && "$(sha256 models/w600k_r50.onnx)" == "$W600K_SHA" ]]; then
  echo "ok       models/w600k_r50.onnx"
else
  fetch models/buffalo_l.zip "$BUFFALO_SHA" \
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
  unzip -o -j models/buffalo_l.zip w600k_r50.onnx -d models
  [[ "$(sha256 models/w600k_r50.onnx)" == "$W600K_SHA" ]] || {
    echo "checksum mismatch for models/w600k_r50.onnx" >&2
    exit 1
  }
  rm -f models/buffalo_l.zip
  echo "verified models/w600k_r50.onnx"
fi

[[ "${1:-}" == "models" ]] && exit 0

# The original UMass host is offline, so figshare (the mirror scikit-learn
# uses) comes first and the Internet Archive copy of the original files is
# the fallback. The checksum guarantees either is the file scikit-learn expects.
fetch data/pairs.txt "$PAIRS_SHA" \
  "https://ndownloader.figshare.com/files/5976006" \
  "http://web.archive.org/web/2id_/http://vis-www.cs.umass.edu/lfw/pairs.txt"

if [[ ! -d data/lfw || ! -f data/lfw/.complete ]]; then
  fetch data/lfw.tgz "$LFW_SHA" \
    "https://ndownloader.figshare.com/files/5976018" \
    "http://web.archive.org/web/2id_/http://vis-www.cs.umass.edu/lfw/lfw.tgz"
  tar -xzf data/lfw.tgz -C data
  touch data/lfw/.complete
  rm -f data/lfw.tgz
fi
echo "ok       data/lfw ($(find data/lfw -name '*.jpg' | wc -l | tr -d ' ') images)"
