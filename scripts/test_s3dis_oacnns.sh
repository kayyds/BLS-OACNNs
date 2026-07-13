#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
WEIGHT="${WEIGHT:-checkpoints/s3dis_oacnns_area5_best.pth}"
SAVE_PATH="${SAVE_PATH:-exp/eval/s3dis_oacnns_area5}"
python tools/test.py \
  --config-file configs/s3dis/s3dis_oacnns_area5.py \
  --num-gpus "${NUM_GPUS:-1}" \
  --options weight="${WEIGHT}" save_path="${SAVE_PATH}"
