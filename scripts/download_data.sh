#!/usr/bin/env bash
# Register the Slovo data and the MediaPipe model in DVC and download them.
# `dvc import-url` stores the source URL + checksum in a .dvc file, so the exact data version is
# versioned in git and can be pushed to / pulled from the DVC remote.
#
#   bash scripts/download_data.sh            # landmarks + trimmed videos + MediaPipe model
#   bash scripts/download_data.sh landmarks  # only what the skeleton branch needs (~1.2 GB)
set -euo pipefail

BASE=https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/slovo
MP_MODEL=https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
WHAT=${1:-all}

mkdir -p data/raw models/mediapipe

fetch() {  # url target
  if [[ -f "$2.dvc" ]]; then dvc update "$2.dvc"; else dvc import-url "$1" "$2"; fi
}

fetch "$MP_MODEL" models/mediapipe/hand_landmarker.task
fetch "$BASE/slovo_mediapipe.json" data/raw/slovo_mediapipe.json
if [[ "$WHAT" == "all" || "$WHAT" == "videos" ]]; then
  fetch "$BASE/slovo.zip" data/raw/slovo.zip
fi
# annotations.csv is inside slovo.zip; it is unpacked by the `unpack_videos` stage:
#   dvc repro unpack_videos
