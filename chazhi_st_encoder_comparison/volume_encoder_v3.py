"""Separable XYZ convolution on ordered daily AB/CD voxel counts."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class PooledVolumeBlock(nn.Module):
    """Pointwise mixing around a depthwise 3×3×3 voxel convolution."""

    def __init__(self, width: int, expanded: int):
        super().__init__()
        self.expand = nn.Conv3d(width, expanded, 1, bias=False)
        self.neighborhood = nn.Conv3d(expanded, expanded, 3, padding=1, groups=expanded, bias=False)
        self.reduce = nn.Conv3d(expanded, width, 1, bias=False)

    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.expand(volume))
        hidden = F.silu(self.neighborhood(hidden))
        return volume + self.reduce(hidden)


class SeparableVolumeEncoder(nn.Module):
    """Map nine full-resolution XYZ history days to 24 local feature volumes.

    Channels are day-major AB/CD pairs. The pointwise stem sees all nine days
    together. Axial depthwise filters cover the fine voxel neighborhood and
    the pooled branch learns context over wider, contiguous XYZ neighborhoods.
    """

    def __init__(self):
        super().__init__()
        width = 16
        self.stem = nn.Conv3d(18, width, 1, bias=False)
        self.fine = nn.ModuleList(
            nn.Conv3d(width, width, kernel, padding=pad, groups=width, bias=False)
            for kernel, pad in (((3, 1, 1), (1, 0, 0)),
                                ((1, 3, 1), (0, 1, 0)),
                                ((1, 1, 3), (0, 0, 1)))
        )
        self.coarse = nn.Sequential(PooledVolumeBlock(width, 80), PooledVolumeBlock(width, 80))
        self.readout = nn.Conv3d(width, 24, 1, bias=False)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        if history.ndim != 5 or history.shape[1] != 18:
            raise ValueError("Voxel histories must have shape [batch, 18, Z, Y, X]")
        z, y, x = history.shape[-3:]
        fine = F.silu(self.stem(history))
        pooled = F.avg_pool3d(fine, kernel_size=2, stride=2, ceil_mode=True, count_include_pad=False)
        coarse = self.coarse(pooled)
        # Replicate each pooled tile, then remove only the excess at odd edges.
        coarse = F.interpolate(coarse, scale_factor=2, mode="nearest")[..., :z, :y, :x]
        for axis in self.fine:
            fine = fine + F.silu(axis(fine))
        return self.readout(fine + coarse)


def build_volume_encoder() -> nn.Module:
    return SeparableVolumeEncoder()
