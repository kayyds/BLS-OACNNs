#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
WEIGHT="${WEIGHT:-checkpoints/scannet_oacnns_full_best.pth}"
SAVE_PATH="${SAVE_PATH:-exp/eval/scannet_oacnns_full}"
python tools/test.py \
  --config-file configs/scannet/scannet_oacnns_full.py \
  --num-gpus "${NUM_GPUS:-1}" \
  --options weight="${WEIGHT}" save_path="${SAVE_PATH}"
