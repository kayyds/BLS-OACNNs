# Configuration Guide

Pointcept loads Python configs recursively through `_base_`. The ScanNet chain
is `full OA-CNNs → slim OA-CNNs → BLS ratio 0.4 → ablation/ratio override`, so
data transforms and optimization settings remain controlled across variants.

## Main experiments

| Experiment | Configuration | Batch × accumulation | TTA |
|---|---|---:|---:|
| ScanNet OA-CNNs | `configs/scannet/scannet_oacnns_full.py` | 8 × 2 | 13 |
| ScanNet slim OA-CNNs | `configs/scannet/scannet_oacnns_slim.py` | 8 × 2 | 13 |
| ScanNet BLS-OACNNs | `configs/scannet/scannet_bls_oacnns_r04.py` | 12 × 1 | 5 |
| S3DIS OA-CNNs | `configs/s3dis/s3dis_oacnns_area5.py` | 8 × 2 | 13 |
| S3DIS BLS-OACNNs | `configs/s3dis/s3dis_bls_oacnns_area5_r04.py` | 16 × 1 | 6 |

`batch_size` is the total micro-batch across all processes. Effective batch is
`batch_size × gradient_accumulation_steps`. Scheduler length is computed in
optimizer steps, not micro-batches.

## BLS parameters

| Key | Meaning | Main value |
|---|---|---:|
| `bls_ratio` | Per-stage prefix selected by `index < depth * ratio` | 0.4 |
| `mapping_groups` | Fixed ReLU mapping branches; `None` derives per stage | `None` |
| `enhancement_groups` | Fixed sigmoid enhancement branches | 2 |
| `regularization` | Ridge coefficient | 1e-4 |
| `use_mapper` | Enable mapping branch | true |
| `use_enhancement` | Enable enhancement branch | true |
| `solver_type` | `analytical` or trainable `mlp` | analytical |

The fixed random weights have `requires_grad=False`. The reported parameter
column uses trainable parameters; `tools/count_parameters.py` prints both total
registered and trainable counts.

## Component ablations

```bash
python tools/train.py --config-file configs/scannet/scannet_bls_no_enhance.py --num-gpus 1
python tools/train.py --config-file configs/scannet/scannet_bls_no_mapper.py --num-gpus 1
python tools/train.py --config-file configs/scannet/scannet_bls_mlp_solver.py --num-gpus 1
```

All three use the registered `BLS_OACNNs` backbone. They differ only in the
branch/solver flag shown by the config; no unregistered special model classes
are required.

## Replacement-ratio ablations

The runnable configs are under `configs/scannet/ratio/` for ratios 0.0, 0.4,
0.6, 0.8, and 1.0. Example:

```bash
python tools/train.py \
  --config-file configs/scannet/ratio/scannet_bls_ratio_06.py \
  --num-gpus 1
```

## Command-line overrides

Pointcept accepts overrides after `--options` as `key=value` pairs:

```bash
python tools/test.py \
  --config-file configs/scannet/scannet_bls_oacnns_r04.py \
  --num-gpus 1 \
  --options weight=checkpoints/model_best.pth save_path=exp/eval/scannet_bls
```
