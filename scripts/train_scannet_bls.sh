#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python tools/train.py \
  --config-file configs/scannet/scannet_bls_oacnns_r04.py \
  --num-gpus "${NUM_GPUS:-1}"
