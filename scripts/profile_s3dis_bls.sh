#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
WEIGHT="${WEIGHT:-checkpoints/s3dis_bls_oacnns_area5_r04_best.pth}"
python tools/profile_inference.py \
  --config-file configs/s3dis/s3dis_bls_oacnns_area5_r04.py \
  --weight "${WEIGHT}" \
  --warmup-scenes "${WARMUP_SCENES:-3}" \
  --output "${OUTPUT:-results/generated/s3dis_bls_profile.csv}"
