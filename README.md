# BLS-OACNNs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19414234.svg)](https://doi.org/10.5281/zenodo.19414234)
[![Version DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21333798.svg)](https://doi.org/10.5281/zenodo.21333798)
# BLS-OACNNs

Official PyTorch implementation of **“Efficient 3D Semantic Segmentation by
Integrating Broad Learning and Sparse Convolution.”** BLS-OACNNs replaces a
configurable prefix of OA-CNN encoder blocks with broad-learning blocks to
reduce trainable parameters and training cost while retaining sparse 3D
convolution for local geometry.

This repository contains the complete Pointcept training/evaluation stack,
ScanNet v2 and S3DIS Area-5 configurations, component and replacement-ratio
ablations, profiling tools, and reproducibility notes.

## Reported results

The following are manuscript-reported values. They are not claimed as a fresh
reproduction by this checkout; see [the results record](results/reproduced_results.md)
for provenance.

### ScanNet v2

| Method | mIoU | mAcc | OA | Trainable params | Training time |
|---|---:|---:|---:|---:|---:|
| OA-CNNs | 76.01 | 83.45 | 91.47 | 51.49M | 17.85 h |
| Slim OA-CNNs | 74.72 | 83.52 | 90.89 | 39.30M | 13.85 h |
| BLS-OACNNs (ratio 0.4) | 75.60 | 83.83 | 91.20 | 28.66M | 8.80 h |

### S3DIS Area-5

| Method | mIoU | Trainable params | Training time |
|---|---:|---:|---:|
| OA-CNNs | 69.94 | 51.49M | 13.51 h |
| BLS-OACNNs (ratio 0.4) | 68.90 | 28.66M | 9.39 h |

## Verified environment

- Ubuntu 64-bit Linux
- Python 3.10
- PyTorch 2.5.0
- CUDA 12.4
- spconv 2.3.8
- NVIDIA RTX 4090

The following versions were verified in the training container, with CUDA
available to PyTorch:

```text
PyTorch: 2.5.0
CUDA runtime: 12.4 (torch.cuda.is_available() == True)
spconv: 2.3.8
```

Check the active environment with:

```bash
python -c "import torch, spconv; print('PyTorch:', torch.__version__, 'CUDA build:', torch.version.cuda, 'CUDA available:', torch.cuda.is_available()); print('spconv:', spconv.__version__)"
```

GPU packages must match the installed CUDA runtime. Follow
[Installation](docs/INSTALLATION.md) rather than installing a different
`spconv-cu*` wheel blindly.

```bash
conda env create -f environment.yml
conda activate bls-oacnns
# Install CUDA-matched PyG extensions and spconv as documented first.
pip install -r requirements.txt
pip install -e .
```

## Data preparation

The datasets are not redistributed. Obtain them under their respective terms,
then follow [Dataset Preparation](docs/DATASET_PREPARATION.md). Configurations
expect processed data at `data/scannet` and `data/s3dis`.

## Training

```bash
# ScanNet v2
bash scripts/train_scannet_oacnns_full.sh
bash scripts/train_scannet_oacnns_slim.sh
bash scripts/train_scannet_bls.sh

# S3DIS Area-5
bash scripts/train_s3dis_oacnns.sh
bash scripts/train_s3dis_bls.sh
```

For component and ratio ablations, see
[Configuration Guide](docs/CONFIGURATION.md). The trainer implements true
gradient accumulation; `batch_size` is the total micro-batch across GPUs and
`gradient_accumulation_steps` controls optimizer-update frequency.

## Evaluation and profiling

Put downloaded weights under `checkpoints/`, or pass an explicit path through
the script environment variable.

```bash
WEIGHT=checkpoints/scannet_bls_oacnns_r04_best.pth \
  bash scripts/test_scannet_bls.sh

WEIGHT=checkpoints/s3dis_bls_oacnns_area5_r04_best.pth \
  bash scripts/test_s3dis_bls.sh

WEIGHT=checkpoints/scannet_bls_oacnns_r04_best.pth \
  bash scripts/profile_scannet_bls.sh
```

The full ScanNet OA-CNN config uses 13 test-time augmentations, the ScanNet
BLS config uses 5, and the S3DIS BLS config uses 6. Timing comparisons must use
the same configuration, batch size, warm-up policy, and hardware.

## Tests

```bash
pytest -q
python -m compileall -q pointcept configs tools
```

The sparse model-forward tests are skipped automatically when CUDA, spconv,
or PyG extensions are unavailable.

## Citation

Publication metadata is still being finalized. `CITATION.cff` records the
software authors; the final paper BibTeX entry will be added after publication.

## Acknowledgements and license

This code builds on [Pointcept](https://github.com/Pointcept/Pointcept) and the
OA-CNN architecture. See [NOTICE](NOTICE) for attribution. The repository is
released under the [MIT License](LICENSE).
