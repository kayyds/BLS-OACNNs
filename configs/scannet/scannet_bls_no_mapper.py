"""Component ablation: BLS-OACNNs without fixed mapping nodes."""

_base_ = ["scannet_bls_oacnns_r04.py"]

seed = 4971649
save_path = "exp/scannet/bls_no_mapper"
model = dict(backbone=dict(use_mapper=False, use_enhancement=True))
