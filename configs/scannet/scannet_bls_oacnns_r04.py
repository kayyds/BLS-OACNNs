"""BLS-OACNNs on ScanNet v2 with a 0.4 replacement ratio."""

_base_ = ["scannet_oacnns_slim.py"]

seed = 38134416
save_path = "exp/scannet/bls_oacnns_r04"
batch_size = 12
gradient_accumulation_steps = 1

model = dict(
    backbone=dict(
        type="BLS_OACNNs",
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

# Five test-time augmentations.  Profiling and evaluation use this same list.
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
                        angle=[0],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    ),
                    dict(type="RandomScale", scale=[0.95, 0.95]),
                ]
            ]
        )
    )
)
