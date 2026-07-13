"""Component ablation: BLS-OACNNs without enhancement nodes."""

_base_ = ["scannet_bls_oacnns_r04.py"]

seed = 21647920
save_path = "exp/scannet/bls_no_enhance"
model = dict(backbone=dict(use_mapper=True, use_enhancement=False))
