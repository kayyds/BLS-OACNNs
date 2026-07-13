# Reproducibility

## Controlled settings

- Use the exact configuration file committed for an experiment.
- Record the resolved config copied to the experiment directory.
- Keep dataset preprocessing, voxel size, split, and TTA count unchanged.
- Record `nvidia-smi`, PyTorch/CUDA/spconv versions, GPU model, and GPU count.
- Use the committed random seed. For a multi-seed study, publish every seed and
  report mean and standard deviation rather than only the best run.
- Do not compare timing from validation (single augmentation) against precise
  testing (multiple augmentations).

## Training and checkpoints

The standard trainer saves `model_last.pth` and `model_best.pth` beneath
`<save_path>/model`. Gradient accumulation is implemented in the trainer and
the final partial accumulation group is scaled by its actual number of
micro-batches.

For a clean run:

```bash
bash scripts/train_scannet_bls.sh
```

For resume, use the generic launcher or equivalent options:

```bash
bash scripts/train.sh \
  -g 1 -d scannet -c scannet_bls_oacnns_r04 \
  -n bls_oacnns_r04 -r true
```

## Evaluation

Standalone evaluation must load the intended checkpoint explicitly. The
analytical BLS weights are solved from each current feature matrix, so results
do not depend on an in-memory weight left by the last training batch.

```bash
WEIGHT=exp/scannet/bls_oacnns_r04/model/model_best.pth \
  bash scripts/test_scannet_bls.sh
```

Export class metrics from the resulting log:

```bash
python tools/export_class_iou.py \
  --log exp/scannet/bls_oacnns_r04/test.log \
  --output results/generated/scannet_class_iou.csv
```

## Inference profiling

Use batch size 1, three warm-up scenes, and the same TTA config for all runs.
The profiling tool reports scene count, mean and standard deviation, throughput,
average allocated CUDA memory, and peak CUDA memory.

```bash
WEIGHT=exp/scannet/bls_oacnns_r04/model/model_best.pth \
  bash scripts/profile_scannet_bls.sh
```

## Result provenance

Tables in the main README are manuscript-reported. Values extracted from logs
in this checkout are listed separately in `results/reproduced_results.md`.
Never replace a reported value with a locally observed value without recording
the checkpoint, config, seed, hardware, and evaluation protocol.
