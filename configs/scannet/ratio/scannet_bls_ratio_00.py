_base_ = ["../scannet_bls_oacnns_r04.py"]

save_path = "exp/scannet/bls_ratio_00"
model = dict(backbone=dict(bls_ratio=0.0))
