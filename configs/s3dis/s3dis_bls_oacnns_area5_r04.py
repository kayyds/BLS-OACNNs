"""BLS-OACNNs on the S3DIS Area-5 protocol."""

_base_ = ["s3dis_oacnns_area5.py"]

seed = 10356165
save_path = "exp/s3dis/bls_oacnns_area5_r04"
batch_size = 16
gradient_accumulation_steps = 1

model = dict(
    backbone=dict(
        type="BLS_OACNNs",
        enc_depth=[3, 3, 7, 6],
        dec_channels=[128, 128, 256, 256],
        use_bls=True,
        bls_ratio=0.4,
        mapping_groups=None,
        enhancement_groups=2,
        regularization=1e-4,
        use_mapper=True,
        use_enhancement=True,
        solver_type="analytical",
        incremental_learning=False,
    )
)

# Six augmentations used by the S3DIS BLS evaluation configuration.
data = dict(
    test=dict(
        test_cfg=dict(
            aug_transform=[
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[angle],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    )
                ]
                for angle in (0, 0.5, 1.0, 1.5)
            ]
            + [
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[angle],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    ),
                    dict(type="RandomScale", scale=[0.95, 0.95]),
                ]
                for angle in (0, 0.5)
            ]
        )
    )
)
