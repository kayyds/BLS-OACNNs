#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
WEIGHT="${WEIGHT:-checkpoints/scannet_bls_oacnns_r04_best.pth}"
python tools/profile_inference.py \
  --config-file configs/scannet/scannet_bls_oacnns_r04.py \
  --weight "${WEIGHT}" \
  --warmup-scenes "${WARMUP_SCENES:-3}" \
  --output "${OUTPUT:-results/generated/scannet_bls_profile.csv}"
