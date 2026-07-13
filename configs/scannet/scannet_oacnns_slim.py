"""Slim OA-CNN baseline used for controlled BLS replacement experiments."""

_base_ = ["scannet_oacnns_full.py"]

seed = 30497252
save_path = "exp/scannet/oacnns_slim"
batch_size = 8
gradient_accumulation_steps = 2
epoch = 600

model = dict(
    backbone=dict(
        enc_depth=[3, 3, 7, 6],
        dec_channels=[128, 128, 256, 256],
    )
)
