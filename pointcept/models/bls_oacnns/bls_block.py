"""Broad-learning blocks used by BLS-OACNNs.

The fixed random mapping and enhancement matrices are deliberately registered
as frozen parameters.  They therefore travel with checkpoints and devices but
are excluded from the trainable-parameter count.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _validate_groups(channels: int, groups: int, name: str) -> None:
    if groups < 1:
        raise ValueError(f"{name} must be positive, got {groups}")
    if channels % groups != 0:
        raise ValueError(
            f"channels ({channels}) must be divisible by {name} ({groups})"
        )


class FixedRandomMapper(nn.Module):
    """Map ``[N, C_in]`` features to ``[N, C_out]`` with frozen branches."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_groups: int = 4,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        _validate_groups(out_channels, num_groups, "mapping_groups")
        self.num_groups = num_groups
        self.out_channels = out_channels
        group_channels = out_channels // num_groups

        self.weight_groups = nn.ParameterList()
        self.bias_groups = nn.ParameterList()
        scale = (2.0 / in_channels) ** 0.5
        for _ in range(num_groups):
            weight = torch.randn(group_channels, in_channels) * scale
            bias = torch.zeros(group_channels)
            self.weight_groups.append(nn.Parameter(weight, requires_grad=False))
            self.bias_groups.append(nn.Parameter(bias, requires_grad=False))

        activations: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
            "identity": lambda value: value,
            "relu": F.relu,
            "tanh": torch.tanh,
        }
        if activation not in activations:
            raise ValueError(
                f"Unsupported mapper activation {activation!r}; "
                f"choose from {sorted(activations)}"
            )
        self.activation_name = activation
        self.activation = activations[activation]

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        if feat.ndim != 2:
            raise ValueError(f"Expected mapper input [N, C], got {tuple(feat.shape)}")
        mapped_features = []
        for weight, bias in zip(self.weight_groups, self.bias_groups):
            weight = weight.to(device=feat.device, dtype=feat.dtype)
            bias = bias.to(device=feat.device, dtype=feat.dtype)
            mapped_features.append(self.activation(F.linear(feat, weight, bias)))
        return torch.cat(mapped_features, dim=1)


class EnhancementNode(nn.Module):
    """Generate sigmoid enhancement features with frozen random branches."""

    def __init__(
        self, in_channels: int, out_channels: int, num_groups: int = 2
    ) -> None:
        super().__init__()
        _validate_groups(out_channels, num_groups, "enhancement_groups")
        self.num_groups = num_groups
        self.out_channels = out_channels
        group_channels = out_channels // num_groups

        self.enhance_weights = nn.ParameterList()
        self.enhance_biases = nn.ParameterList()
        scale = (2.0 / in_channels) ** 0.5
        for _ in range(num_groups):
            weight = torch.randn(group_channels, in_channels) * scale
            bias = torch.zeros(group_channels)
            self.enhance_weights.append(nn.Parameter(weight, requires_grad=False))
            self.enhance_biases.append(nn.Parameter(bias, requires_grad=False))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        if feat.ndim != 2:
            raise ValueError(
                f"Expected enhancement input [N, C], got {tuple(feat.shape)}"
            )
        enhanced_features = []
        for weight, bias in zip(self.enhance_weights, self.enhance_biases):
            weight = weight.to(device=feat.device, dtype=feat.dtype)
            bias = bias.to(device=feat.device, dtype=feat.dtype)
            enhanced_features.append(torch.sigmoid(F.linear(feat, weight, bias)))
        return torch.cat(enhanced_features, dim=1)


class AnalyticalLinearSolver(nn.Module):
    """Ridge-regression solver for broad features.

    The linear system is solved in float32 without SVD or a pseudo-inverse:

    ``W = (A.T @ A + lambda * I)^-1 @ A.T @ Y``.

    Solving is batch-local and does not participate in back-propagation.  The
    returned weight still multiplies the original broad features, so gradients
    can flow to trainable upstream features and the fusion layer.
    """

    def __init__(
        self, in_channels: int, out_channels: int, regularization: float = 1e-4
    ) -> None:
        super().__init__()
        if regularization <= 0:
            raise ValueError("regularization must be greater than zero")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.regularization = float(regularization)
        # Kept only for introspection within the current process.  It is
        # intentionally recomputed for every input and is not checkpoint state.
        self.output_weights: Optional[torch.Tensor] = None

    @property
    def lambda_reg(self) -> float:
        """Backward-compatible name used by earlier experiments."""

        return self.regularization

    def solve_weights(self, broad: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if broad.ndim != 2 or target.ndim != 2:
            raise ValueError("broad and target must both have shape [N, C]")
        if broad.shape[0] != target.shape[0]:
            raise ValueError("broad and target must contain the same number of rows")
        if broad.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} broad channels, got {broad.shape[1]}"
            )
        if target.shape[1] != self.out_channels:
            raise ValueError(
                f"Expected {self.out_channels} target channels, got {target.shape[1]}"
            )

        with torch.no_grad():
            original_dtype = broad.dtype
            a = torch.nan_to_num(
                broad.detach().float(), nan=0.0, posinf=1e3, neginf=-1e3
            ).clamp_(-1e3, 1e3)
            y = torch.nan_to_num(
                target.detach().float(), nan=0.0, posinf=1e3, neginf=-1e3
            ).clamp_(-1e3, 1e3)

            ata = torch.nan_to_num(
                a.transpose(0, 1).matmul(a), nan=0.0, posinf=1e6, neginf=-1e6
            ).clamp_(-1e6, 1e6)
            aty = torch.nan_to_num(
                a.transpose(0, 1).matmul(y), nan=0.0, posinf=1e6, neginf=-1e6
            ).clamp_(-1e6, 1e6)

            diagonal = torch.diagonal(ata)
            scale = diagonal.abs().mean().clamp_min(1.0)
            base_regularization = self.regularization * scale
            eye = torch.eye(
                self.in_channels, device=broad.device, dtype=torch.float32
            )

            weights = None
            for factor in (1.0, 10.0, 100.0, 1e3, 1e4, 1e5):
                try:
                    candidate = torch.linalg.solve(
                        ata + base_regularization * factor * eye, aty
                    )
                except RuntimeError:
                    continue
                if torch.isfinite(candidate).all():
                    weights = candidate
                    break

            if weights is None:
                denominator = (
                    diagonal.abs().unsqueeze(1) + base_regularization * 1e5
                ).clamp_min(1.0)
                weights = aty / denominator

            weights = torch.nan_to_num(
                weights, nan=0.0, posinf=1e3, neginf=-1e3
            ).clamp_(-1e3, 1e3)
            self.output_weights = weights.to(dtype=original_dtype).detach()
        return self.output_weights

    def forward(
        self, broad: torch.Tensor, target: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        weights = (
            self.solve_weights(broad, target)
            if target is not None
            else self.output_weights
        )
        if weights is None:
            raise RuntimeError(
                "AnalyticalLinearSolver needs a target on its first forward call"
            )
        weights = weights.to(device=broad.device, dtype=broad.dtype)
        return broad.matmul(weights)


class MLPLinearSolver(nn.Module):
    """Trainable nonlinear substitute used by the solver ablation."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        hidden_channels = max(in_channels, out_channels)
        self.layers = nn.Sequential(
            nn.Linear(in_channels, hidden_channels, bias=False),
            nn.ReLU(),
            nn.Linear(hidden_channels, out_channels, bias=False),
        )

    def forward(self, broad: torch.Tensor) -> torch.Tensor:
        return self.layers(broad)


class FeatureFusion(nn.Module):
    """Fuse reconstructed broad features with the original ``[N, C]`` input."""

    def __init__(
        self,
        channels: int,
        norm_fn: Callable[[int], nn.Module] = nn.BatchNorm1d,
    ) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(channels * 2, channels, bias=False),
            norm_fn(channels),
            nn.ReLU(),
        )

    def forward(self, original: torch.Tensor, reconstructed: torch.Tensor) -> torch.Tensor:
        return self.layers(torch.cat([original, reconstructed], dim=1)) + original


class BLSBlock(nn.Module):
    """Broad-learning block for dense feature matrices.

    Args:
        channels: Number of input and output channels.
        mapping_groups: Number of fixed feature-mapping branches.
        enhancement_groups: Number of fixed enhancement branches.
        regularization: Ridge-regression coefficient.
        use_mapper: Enable the ReLU feature mapper.
        use_enhancement: Enable sigmoid enhancement nodes.
        solver_type: ``"analytical"`` or the trainable ``"mlp"`` ablation.

    Input and output both have shape ``[N, channels]``.  With both branches
    enabled, their outputs are concatenated to ``[N, 2 * channels]`` before
    reconstruction and residual fusion.
    """

    def __init__(
        self,
        channels: int,
        mapping_groups: int = 4,
        enhancement_groups: int = 2,
        regularization: float = 1e-4,
        use_mapper: bool = True,
        use_enhancement: bool = True,
        solver_type: str = "analytical",
        norm_fn: Callable[[int], nn.Module] = nn.BatchNorm1d,
    ) -> None:
        super().__init__()
        if not use_mapper and not use_enhancement:
            raise ValueError("At least one BLS feature branch must be enabled")
        if solver_type not in {"analytical", "mlp"}:
            raise ValueError("solver_type must be 'analytical' or 'mlp'")

        self.channels = channels
        self.use_mapper = use_mapper
        self.use_enhancement = use_enhancement
        self.solver_type = solver_type

        self.mapper = (
            FixedRandomMapper(channels, channels, mapping_groups, activation="relu")
            if use_mapper
            else None
        )
        self.enhancer = (
            EnhancementNode(channels, channels, enhancement_groups)
            if use_enhancement
            else None
        )
        broad_channels = channels * (int(use_mapper) + int(use_enhancement))
        self.solver = (
            AnalyticalLinearSolver(broad_channels, channels, regularization)
            if solver_type == "analytical"
            else MLPLinearSolver(broad_channels, channels)
        )
        self.fusion = FeatureFusion(channels, norm_fn=norm_fn)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        if feat.ndim != 2 or feat.shape[1] != self.channels:
            raise ValueError(
                f"Expected BLSBlock input [N, {self.channels}], got {tuple(feat.shape)}"
            )
        mapped = self.mapper(feat) if self.mapper is not None else None
        # The published implementation builds mapping and enhancement branches
        # in parallel from the same sparse feature matrix.
        enhanced = self.enhancer(feat) if self.enhancer is not None else None
        broad = torch.cat(
            [branch for branch in (mapped, enhanced) if branch is not None], dim=1
        )
        if self.solver_type == "analytical":
            reconstructed = self.solver(broad, target=feat)
        else:
            reconstructed = self.solver(broad)
        return self.fusion(feat, reconstructed)


# Compatibility aliases for checkpoints, imports, and experiment notebooks
# produced by the earlier single-file implementation.
BLSFeatureMapper = FixedRandomMapper
BLSEnhancementNode = EnhancementNode
BLSOutputSolver = AnalyticalLinearSolver


__all__ = [
    "AnalyticalLinearSolver",
    "BLSBlock",
    "BLSEnhancementNode",
    "BLSFeatureMapper",
    "BLSOutputSolver",
    "EnhancementNode",
    "FeatureFusion",
    "FixedRandomMapper",
    "MLPLinearSolver",
]
