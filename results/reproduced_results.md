# Result Provenance

## Manuscript-reported results

The tables and CSV files in this directory transcribe the manuscript values
provided with the project. They are reference targets, not proof that this
checkout has reproduced every experiment.

## Locally observed artifact

The retained local log `s3dis_bls_oacnns_train.out` records one S3DIS Area-5
BLS-OACNNs training run:

| Field | Observed value |
|---|---:|
| Start | 2026-07-03 18:06:41 |
| End | 2026-07-04 03:29:57 |
| Seed | 10356165 |
| Trainable parameters logged | 28,663,885 |
| Best validation mIoU | 61.90% |
| Last validation mIoU / mAcc / OA | 58.52 / 67.36 / 87.07 |

This log does not contain GPU model or package-version metadata and therefore
is not a complete reproducibility record. It also does not substantiate the
manuscript-reported S3DIS mIoU of 68.90%; that value requires the corresponding
released checkpoint and precise test protocol.
