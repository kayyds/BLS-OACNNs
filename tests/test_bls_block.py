import importlib.util
from pathlib import Path

import pytest


torch = pytest.importorskip("torch")

# Load the dense block directly so these tests do not require the optional
# sparse-CUDA Pointcept stack.
MODULE_PATH = (
    Path(__file__).parents[1]
    / "pointcept"
    / "models"
    / "bls_oacnns"
    / "bls_block.py"
)
SPEC = importlib.util.spec_from_file_location("bls_block_under_test", MODULE_PATH)
BLS_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BLS_MODULE)

AnalyticalLinearSolver = BLS_MODULE.AnalyticalLinearSolver
BLSBlock = BLS_MODULE.BLSBlock
FixedRandomMapper = BLS_MODULE.FixedRandomMapper


@pytest.mark.parametrize(
    ("use_mapper", "use_enhancement", "solver_type"),
    [
        (True, True, "analytical"),
        (True, False, "analytical"),
        (False, True, "analytical"),
        (True, True, "mlp"),
    ],
)
def test_output_shape_and_finite(use_mapper, use_enhancement, solver_type):
    block = BLSBlock(
        channels=8,
        mapping_groups=2,
        enhancement_groups=2,
        use_mapper=use_mapper,
        use_enhancement=use_enhancement,
        solver_type=solver_type,
    )
    output = block(torch.randn(24, 8))
    assert output.shape == (24, 8)
    assert torch.isfinite(output).all()


def test_random_weights_are_frozen_and_checkpointed():
    mapper = FixedRandomMapper(8, 8, num_groups=2)
    assert all(not parameter.requires_grad for parameter in mapper.parameters())
    state = mapper.state_dict()
    assert "weight_groups.0" in state
    assert "bias_groups.0" in state


def test_solver_output_is_finite_for_non_finite_input():
    solver = AnalyticalLinearSolver(8, 4, regularization=1e-4)
    broad = torch.randn(32, 8)
    target = torch.randn(32, 4)
    broad[0, 0] = float("nan")
    target[1, 0] = float("inf")
    output = solver(broad, target=target)
    assert output.shape == (32, 4)
    assert torch.isfinite(output).all()


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError, match="At least one"):
        BLSBlock(8, use_mapper=False, use_enhancement=False)
    with pytest.raises(ValueError, match="divisible"):
        FixedRandomMapper(8, 10, num_groups=4)
