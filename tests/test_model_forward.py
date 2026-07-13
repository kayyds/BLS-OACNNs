import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("spconv.pytorch")
pytest.importorskip("torch_geometric")
pytest.importorskip("torch_scatter")
pytest.importorskip("torch_cluster")
pytest.importorskip("timm")

from pointcept.models.bls_oacnns import BLSOACNNs


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="spconv model-forward test requires CUDA"
)


@pytest.mark.parametrize("num_classes", [20, 13])
def test_tiny_sparse_model_forward(num_classes):
    model = BLSOACNNs(
        in_channels=9,
        num_classes=num_classes,
        embed_channels=8,
        enc_channels=(8, 8, 16, 16),
        groups=(2, 2, 4, 4),
        enc_depth=(1, 1, 1, 1),
        dec_channels=(8, 8, 16, 16),
        point_grid_size=((2,), (2,), (2,), (2,)),
        dec_depth=(1, 1, 1, 1),
        enc_num_ref=(2, 2, 2, 2),
        bls_ratio=1.0,
        enhancement_groups=2,
    ).cuda().eval()

    generator = torch.Generator().manual_seed(7)
    flat = torch.randperm(32**3, generator=generator)[:512]
    grid_coord = torch.stack(
        (flat // (32 * 32), (flat // 32) % 32, flat % 32), dim=1
    ).cuda()
    input_dict = {
        "grid_coord": grid_coord,
        "feat": torch.randn(512, 9, device="cuda"),
        "offset": torch.tensor([512], device="cuda"),
    }
    with torch.inference_mode():
        output = model(input_dict)
    assert output.shape == (512, num_classes)
    assert torch.isfinite(output).all()
