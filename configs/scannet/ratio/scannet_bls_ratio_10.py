_base_ = ["../scannet_bls_oacnns_r04.py"]

save_path = "exp/scannet/bls_ratio_10"
model = dict(backbone=dict(bls_ratio=1.0))
