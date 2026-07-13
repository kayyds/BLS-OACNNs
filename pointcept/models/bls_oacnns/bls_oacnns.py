"""Sparse BLS-OACNNs semantic-segmentation backbone."""

from __future__ import annotations

from functools import partial

import spconv.pytorch as spconv
import torch
import torch.nn as nn
from timm.layers import trunc_normal_
from torch_geometric.nn.pool import voxel_grid

from ..builder import MODELS
from ..oacnns.oacnns_v1m1_base import BasicBlock, UpBlock
from ..utils.misc import offset2batch
from .bls_block import (
    AnalyticalLinearSolver,
    EnhancementNode,
    FixedRandomMapper,
    MLPLinearSolver,
)


def use_bls_block(index: int, depth: int, bls_ratio: float) -> bool:
    """Return whether an encoder position is replaced by a BLS block."""

    if depth <= 0:
        raise ValueError("depth must be positive")
    if not 0.0 <= bls_ratio <= 1.0:
        raise ValueError("bls_ratio must be in [0, 1]")
    return index < depth * bls_ratio


class BLSBasicBlock(nn.Module):
    """Apply a broad-learning transform followed by a sparse local convolution."""

    def __init__(
        self,
        embed_channels: int,
        norm_fn,
        indice_key: str,
        mapping_groups: int,
        enhancement_groups: int,
        regularization: float,
        use_mapper: bool,
        use_enhancement: bool,
        solver_type: str,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if not use_mapper and not use_enhancement:
            raise ValueError("At least one BLS feature branch must be enabled")
        if solver_type not in {"analytical", "mlp"}:
            raise ValueError("solver_type must be 'analytical' or 'mlp'")
        self.use_mapper = use_mapper
        self.use_enhancement = use_enhancement
        self.solver_type = solver_type

        # Attribute names intentionally match the original implementation so
        # its trained mapper/enhancer/fusion weights remain loadable.
        self.bls_mapper = (
            FixedRandomMapper(
                embed_channels,
                embed_channels,
                num_groups=mapping_groups,
                activation="relu",
            )
            if use_mapper
            else None
        )
        self.bls_enhancer = (
            EnhancementNode(
                embed_channels,
                embed_channels,
                num_groups=enhancement_groups,
            )
            if use_enhancement
            else None
        )
        broad_channels = embed_channels * (
            int(use_mapper) + int(use_enhancement)
        )
        self.bls_solver = (
            AnalyticalLinearSolver(
                broad_channels,
                embed_channels,
                regularization=regularization,
            )
            if solver_type == "analytical"
            else MLPLinearSolver(broad_channels, embed_channels)
        )
        self.fusion = nn.Sequential(
            nn.Linear(embed_channels * 2, embed_channels, bias=False),
            norm_fn(embed_channels),
            nn.ReLU(),
        )
        self.voxel_block = spconv.SparseSequential(
            spconv.SubMConv3d(
                embed_channels,
                embed_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                indice_key=indice_key,
                bias=bias,
            ),
            norm_fn(embed_channels),
            nn.ReLU(),
        )

    def forward(self, x, clusters=None):
        feat = x.features
        mapped = self.bls_mapper(feat) if self.bls_mapper is not None else None
        enhanced = (
            self.bls_enhancer(feat) if self.bls_enhancer is not None else None
        )
        broad = torch.cat(
            [branch for branch in (mapped, enhanced) if branch is not None], dim=1
        )
        if self.solver_type == "analytical":
            reconstructed = self.bls_solver(broad, target=feat)
        else:
            reconstructed = self.bls_solver(broad)
        feat = self.fusion(torch.cat([feat, reconstructed], dim=1)) + feat
        x = x.replace_feature(feat)
        return self.voxel_block(x)


class BLSDownBlock(nn.Module):
    """Downsample and mix BLS replacements with original OA-CNN blocks."""

    def __init__(
        self,
        in_channels: int,
        embed_channels: int,
        depth: int,
        sp_indice_key: str,
        point_grid_size,
        groups: int,
        norm_fn,
        sub_indice_key: str,
        bls_ratio: float,
        mapping_groups: int | None,
        enhancement_groups: int,
        regularization: float,
        use_mapper: bool,
        use_enhancement: bool,
        solver_type: str,
        down_ratio: int = 2,
    ) -> None:
        super().__init__()
        self.point_grid_size = point_grid_size
        self.down = spconv.SparseSequential(
            spconv.SparseConv3d(
                in_channels,
                embed_channels,
                kernel_size=down_ratio,
                stride=down_ratio,
                indice_key=sp_indice_key,
                bias=False,
            ),
            norm_fn(embed_channels),
            nn.ReLU(),
        )

        stage_mapping_groups = (
            mapping_groups if mapping_groups is not None else max(2, groups // 2)
        )
        self.blocks = nn.ModuleList()
        for index in range(depth):
            if use_bls_block(index, depth, bls_ratio):
                block = BLSBasicBlock(
                    embed_channels=embed_channels,
                    norm_fn=norm_fn,
                    indice_key=sub_indice_key,
                    mapping_groups=stage_mapping_groups,
                    enhancement_groups=enhancement_groups,
                    regularization=regularization,
                    use_mapper=use_mapper,
                    use_enhancement=use_enhancement,
                    solver_type=solver_type,
                )
            else:
                block = BasicBlock(
                    in_channels=embed_channels,
                    embed_channels=embed_channels,
                    depth=len(point_grid_size) + 1,
                    groups=groups,
                    grid_size=point_grid_size,
                    norm_fn=norm_fn,
                    indice_key=sub_indice_key,
                )
            self.blocks.append(block)

    def forward(self, x):
        x = self.down(x)
        coord = x.indices[:, 1:].float()
        batch = x.indices[:, 0]
        clusters = []
        for grid_size in self.point_grid_size:
            cluster = voxel_grid(pos=coord, size=grid_size, batch=batch)
            _, cluster = torch.unique(cluster, return_inverse=True)
            clusters.append(cluster)
        for block in self.blocks:
            x = block(x, clusters)
        return x


@MODELS.register_module(name=["BLS_OACNNs", "BLSOACNNs"])
class BLSOACNNs(nn.Module):
    """OA-CNN encoder with configurable BLS block replacement.

    ``bls_ratio`` is applied independently in each encoder stage using
    :func:`use_bls_block`.  The stem, downsampling path, decoder, and classifier
    retain the architecture used by the reported BLS experiments.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        embed_channels: int = 64,
        enc_num_ref=(16, 16, 16, 16),
        enc_channels=(64, 64, 128, 256),
        groups=(2, 4, 8, 16),
        enc_depth=(2, 3, 6, 4),
        down_ratio=(2, 2, 2, 2),
        dec_channels=(96, 96, 128, 256),
        point_grid_size=((16, 32, 64), (8, 16, 24), (4, 8, 12), (2, 4, 6)),
        dec_depth=(2, 2, 2, 2),
        use_bls: bool = True,
        bls_ratio: float = 0.4,
        mapping_groups: int | None = None,
        enhancement_groups: int = 2,
        regularization: float = 1e-4,
        use_mapper: bool = True,
        use_enhancement: bool = True,
        solver_type: str = "analytical",
        incremental_learning: bool = False,
    ) -> None:
        super().__init__()
        if not 0.0 <= bls_ratio <= 1.0:
            raise ValueError("bls_ratio must be in [0, 1]")
        lengths = {
            len(enc_channels),
            len(enc_num_ref),
            len(groups),
            len(enc_depth),
            len(down_ratio),
            len(dec_channels),
            len(point_grid_size),
            len(dec_depth),
        }
        if len(lengths) != 1:
            raise ValueError("All encoder/decoder stage settings must have equal length")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.num_stages = len(enc_channels)
        self.embed_channels = embed_channels
        self.enc_channels = list(enc_channels)
        self.use_bls = use_bls
        self.bls_ratio = bls_ratio if use_bls else 0.0
        self.incremental_learning = incremental_learning

        norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)

        # Two-convolution stem used by the reported BLS experiments.  Do not
        # silently add the baseline's third convolution: that changes both the
        # 28.66M parameter count and checkpoint keys.
        self.stem = spconv.SparseSequential(
            spconv.SubMConv3d(
                in_channels,
                embed_channels,
                kernel_size=3,
                padding=1,
                indice_key="stem",
                bias=False,
            ),
            norm_fn(embed_channels),
            nn.ReLU(),
            spconv.SubMConv3d(
                embed_channels,
                embed_channels,
                kernel_size=3,
                padding=1,
                indice_key="stem",
                bias=False,
            ),
            norm_fn(embed_channels),
            nn.ReLU(),
        )

        self.enc = nn.ModuleList()
        self.dec = nn.ModuleList()
        for stage in range(self.num_stages):
            self.enc.append(
                BLSDownBlock(
                    in_channels=(
                        embed_channels if stage == 0 else enc_channels[stage - 1]
                    ),
                    embed_channels=enc_channels[stage],
                    depth=enc_depth[stage],
                    norm_fn=norm_fn,
                    groups=groups[stage],
                    point_grid_size=point_grid_size[stage],
                    sp_indice_key=f"spconv{stage}",
                    sub_indice_key=f"subm{stage + 1}",
                    bls_ratio=self.bls_ratio,
                    mapping_groups=mapping_groups,
                    enhancement_groups=enhancement_groups,
                    regularization=regularization,
                    use_mapper=use_mapper,
                    use_enhancement=use_enhancement,
                    solver_type=solver_type,
                    down_ratio=down_ratio[stage],
                )
            )
            self.dec.append(
                UpBlock(
                    in_channels=(
                        enc_channels[-1]
                        if stage == self.num_stages - 1
                        else dec_channels[stage + 1]
                    ),
                    skip_channels=(
                        embed_channels if stage == 0 else enc_channels[stage - 1]
                    ),
                    embed_channels=dec_channels[stage],
                    depth=dec_depth[stage],
                    norm_fn=norm_fn,
                    sp_indice_key=f"spconv{stage}",
                    sub_indice_key=f"subm{stage}",
                    down_ratio=down_ratio[stage],
                )
            )

        self.final = spconv.SubMConv3d(
            dec_channels[0], num_classes, kernel_size=1
        )
        if incremental_learning:
            stage_channels = [embed_channels, *enc_channels[:-1]]
            self.incremental_modules = nn.ModuleList(
                EnhancementNode(channels, channels, enhancement_groups)
                for channels in stage_channels
            )
        self.apply(self._init_weights)

    def forward(self, input_dict):
        discrete_coord = input_dict["grid_coord"]
        feat = input_dict["feat"]
        offset = input_dict["offset"]
        batch = offset2batch(offset)
        x = spconv.SparseConvTensor(
            features=feat,
            indices=torch.cat([batch.unsqueeze(-1), discrete_coord], dim=1)
            .int()
            .contiguous(),
            spatial_shape=(torch.max(discrete_coord, dim=0).values + 1).tolist(),
            batch_size=int(batch[-1].item()) + 1,
        )

        x = self.stem(x)
        skips = [x]
        for encoder in self.enc:
            x = encoder(x)
            skips.append(x)

        if self.incremental_learning:
            for index, enhancer in enumerate(self.incremental_modules):
                skip = skips[index]
                skips[index] = skip.replace_feature(
                    skip.features + enhancer(skip.features)
                )

        x = skips.pop()
        for stage in reversed(range(self.num_stages)):
            x = self.dec[stage](x, skips.pop())
        return self.final(x).features

    @staticmethod
    def _init_weights(module) -> None:
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, spconv.SubMConv3d):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.BatchNorm1d):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)


# Public compatibility name used by the existing configuration files.
BLS_OACNNs = BLSOACNNs


__all__ = [
    "BLSBasicBlock",
    "BLSDownBlock",
    "BLSOACNNs",
    "BLS_OACNNs",
    "use_bls_block",
]
