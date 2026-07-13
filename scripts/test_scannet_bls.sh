#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
WEIGHT="${WEIGHT:-checkpoints/scannet_bls_oacnns_r04_best.pth}"
SAVE_PATH="${SAVE_PATH:-exp/eval/scannet_bls_oacnns_r04}"
python tools/test.py \
  --config-file configs/scannet/scannet_bls_oacnns_r04.py \
  --num-gpus "${NUM_GPUS:-1}" \
  --options weight="${WEIGHT}" save_path="${SAVE_PATH}"
