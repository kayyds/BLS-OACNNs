#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
WEIGHT="${WEIGHT:-checkpoints/scannet_oacnns_full_best.pth}"
python tools/profile_inference.py \
  --config-file configs/scannet/scannet_oacnns_full.py \
  --weight "${WEIGHT}" \
  --warmup-scenes "${WARMUP_SCENES:-3}" \
  --output "${OUTPUT:-results/generated/scannet_oacnns_profile.csv}"
