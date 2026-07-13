# Dataset Preparation

The repository does not redistribute ScanNet v2 or S3DIS. Download each
dataset only after accepting its official terms.

## ScanNet v2

After obtaining the original scans and annotations, run the preprocessing
script included in this repository:

```bash
python pointcept/datasets/preprocessing/scannet/preprocess_scannet.py \
  --dataset_root /path/to/raw/scannet \
  --output_root data/scannet \
  --num_workers 8
```

The expected layout is:

```text
data/scannet/
├── train/
├── val/
└── test/
```

- Input features: coordinates, RGB, and normals
- Model input dimension: 9
- Voxel size: 0.02 m
- Semantic classes: 20

The script reads the official split and label metadata already stored under
`pointcept/datasets/preprocessing/scannet/meta_data`.

## S3DIS

Prepare all six areas from `Stanford3dDataset_v1.2`:

```bash
python pointcept/datasets/preprocessing/s3dis/preprocess_s3dis.py \
  --dataset_root /path/to/Stanford3dDataset_v1.2 \
  --output_root data/s3dis \
  --splits Area_1 Area_2 Area_3 Area_4 Area_5 Area_6 \
  --num_workers 4
```

To include mesh normals, also provide `--raw_root` pointing to
`Stanford2d3dDataset_noXYZ` and add `--parse_normal`.

```text
data/s3dis/
├── Area_1/
├── Area_2/
├── Area_3/
├── Area_4/
├── Area_5/
└── Area_6/
```

- Training: Areas 1, 2, 3, 4, and 6
- Validation/test: Area 5
- Model input dimension: 9 (coordinates, RGB, normals)
- Voxel size: 0.02 m
- Semantic classes: 13

If normals are omitted during preprocessing, update `feat_keys` and
`in_channels` consistently; the supplied paper configs expect normals.
